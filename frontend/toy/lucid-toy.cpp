#include "AST.h"
#include "Lexer.h"
#include "Parser.h"
#include "Ops.h"
#include "Dialect.h"
#include "ASTDumper.h"
#include "MLIRGen.h"
#include "Passes.h"
#include "mlir/Dialect/Affine/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/InitAllDialects.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/LLVMIR/Transforms/InlinerInterfaceImpl.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "llvm/ExecutionEngine/Orc/LLJIT.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorOr.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include <cstddef>
#include <optional>
using namespace lucid_frontend::toy;
namespace cl = llvm::cl;
namespace {
enum class Stage {
  None,
  AST,
  ToyInitial,
  ToyInline,
  ToyShape,
  ToyOpt,
  Linalg,
  Affine,
  AffineOpt,
  LLVMDialect,
  LLVMIR,
  Trace,
};

enum class RunMode { Native, JIT };
} // namespace

static cl::opt<std::string> inputFileName(cl::Positional,
                                          cl::desc("<input toy file>"),
                                          cl::init("-"),
                                          cl::value_desc("filename"));

static cl::opt<Stage> emitStage(
    "emit", cl::desc("Stop after and dump the selected compilation stage"),
    cl::values(clEnumValN(Stage::AST, "ast", "AST")),
    cl::values(clEnumValN(Stage::ToyInitial, "toy-initial", "initial Toy IR")),
    cl::values(clEnumValN(Stage::ToyInline, "toy-inline", "inlined Toy IR")),
    cl::values(clEnumValN(Stage::ToyShape, "toy-shape", "shape-inferred Toy IR")),
    cl::values(clEnumValN(Stage::ToyOpt, "toy", "canonicalized Toy IR")),
    cl::values(clEnumValN(Stage::ToyOpt, "toy-opt", "canonicalized Toy IR")),
    cl::values(clEnumValN(Stage::Linalg, "linalg", "Linalg IR")),
    cl::values(clEnumValN(Stage::Affine, "affine", "lowered Affine IR")),
    cl::values(clEnumValN(Stage::AffineOpt, "affine-opt", "optimized Affine IR")),
    cl::values(clEnumValN(Stage::LLVMDialect, "LLVM", "LLVM dialect")),
    cl::values(clEnumValN(Stage::LLVMIR, "llvm-ir", "LLVM IR")),
    cl::values(clEnumValN(Stage::Trace, "trace", "all eight compilation stages")));

static cl::opt<RunMode> runMode(
    "run", cl::desc("Select how to run the program"),
    cl::values(clEnumValN(RunMode::Native, "native",
                          "generate native executable (default)")),
    cl::values(clEnumValN(RunMode::JIT, "jit", "JIT compile and run")),
    cl::init(RunMode::Native));

/// Returns a lucid_frontend AST resulting from parsing the file or a nullptr on error.
static ModuleAST * parseInputFile(llvm::StringRef filename) {
  static llvm::BumpPtrAllocator allocator;
  llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> fileOrErr =
      llvm::MemoryBuffer::getFileOrSTDIN(filename);
  if (std::error_code ec = fileOrErr.getError()) {
    llvm::errs() << "Could not open input file: " << ec.message() << "\n";
    return nullptr;
  }
  auto buffer = fileOrErr.get()->getBuffer();
  LexerBuffer lexer(buffer.begin(), buffer.end(), filename);
  Parser parser(allocator, lexer);
  return parser.parseModule();
}

static mlir::OwningOpRef<mlir::ModuleOp>
MLIRLowerProcess(mlir::MLIRContext &context, ModuleAST *moduleAST) {
  mlir::DialectRegistry registry;
  mlir::LLVM::registerInlinerInterface(registry);
  mlir::func::registerInlinerExtension(registry);
  context.appendDialectRegistry(registry);
  context.getOrLoadDialect<ToyDialect>();

  const bool dumpTrace = emitStage == Stage::Trace;
  const Stage stopStage = dumpTrace ? Stage::LLVMIR : emitStage;
  auto dump = [&](llvm::StringRef title, mlir::ModuleOp module) {
    if (!dumpTrace)
      return;
    llvm::outs() << "\n//===--- " << title << " ---===//\n";
    module.print(llvm::outs());
    llvm::outs() << "\n";
  };
  auto runPipeline = [&](mlir::ModuleOp module, mlir::PassManager &pm,
                         llvm::StringRef stage) -> bool {
    if (mlir::failed(mlir::applyPassManagerCLOptions(pm)) ||
        mlir::failed(pm.run(module))) {
      llvm::errs() << "Compilation failed before " << stage << "\n";
      return false;
    }
    dump(stage, module);
    return true;
  };

  // 2. Initial Toy dialect.
  auto module = mlirGen(context, *moduleAST);
  if (!module || mlir::failed(mlir::verify(*module))) {
    llvm::errs() << "MLIR generation or initial IR verification failed\n";
    return nullptr;
  }
  dump("2. Initial Toy dialect", *module);
  if (stopStage == Stage::ToyInitial)
    return module;

  // 3. Inlined Toy dialect.
  {
    mlir::PassManager pm(&context);
    pm.addPass(mlir::createInlinerPass());
    if (!runPipeline(*module, pm, "3. Toy dialect after inlining"))
      return nullptr;
  }
  if (stopStage == Stage::ToyInline)
    return module;

  // 4. Toy dialect after shape inference.
  {
    mlir::PassManager pm(&context);
    pm.nest<FuncOp>().addPass(createShapeInferencePass());
    if (!runPipeline(*module, pm, "4. Toy dialect after shape inference"))
      return nullptr;
  }
  if (stopStage == Stage::ToyShape)
    return module;

  // 5. Canonicalize and eliminate common subexpressions while still in Toy.
  {
    mlir::PassManager pm(&context);
    auto &funcPM = pm.nest<FuncOp>();
    funcPM.addPass(mlir::createCanonicalizerPass());
    funcPM.addPass(mlir::createCSEPass());
    if (!runPipeline(*module, pm,
                     "5. Toy dialect after canonicalizer and CSE"))
      return nullptr;
  }
  if (stopStage == Stage::ToyOpt)
    return module;

  // Optional export branch; Linalg is not part of the main Affine pipeline.
  if (stopStage == Stage::Linalg) {
    mlir::PassManager pm(&context);
    pm.addPass(createLinalgLoweringPass());
    if (!runPipeline(*module, pm, "Linalg dialect"))
      return nullptr;
    return module;
  }

  // 6. Affine dialect immediately after lowering.
  {
    mlir::PassManager pm(&context);
    pm.addPass(createAffineLoweringPass());
    if (!runPipeline(*module, pm, "6. Affine dialect after lowering"))
      return nullptr;
  }
  if (stopStage == Stage::Affine)
    return module;

  // 7. Canonicalize, eliminate CSEs, fuse loops, and replace affine scalars.
  {
    mlir::PassManager pm(&context);
    auto &funcPM = pm.nest<mlir::func::FuncOp>();
    funcPM.addPass(mlir::createCanonicalizerPass());
    funcPM.addPass(mlir::createCSEPass());
    funcPM.addPass(mlir::affine::createLoopFusionPass());
    funcPM.addPass(mlir::affine::createAffineScalarReplacementPass());
    if (!runPipeline(*module, pm, "7. Affine dialect after optimizations"))
      return nullptr;
  }
  if (stopStage == Stage::AffineOpt)
    return module;

  // LLVM dialect is an intermediate step; LLVM IR itself is stage 8.
  mlir::PassManager pm(&context);
  pm.addPass(createLowerToLLVMPass());
  pm.addPass(mlir::LLVM::createDIScopeForLLVMFuncOpPass());
  if (mlir::failed(mlir::applyPassManagerCLOptions(pm)) ||
      mlir::failed(pm.run(*module))) {
    llvm::errs() << "Compilation failed before LLVM IR\n";
    return nullptr;
  }
  return module;
}

std::unique_ptr<llvm::Module> lowerTollvm(llvm::LLVMContext& llvmContext, mlir::ModuleOp module) {
    // register the buildin dialect interface on mlir
    // this will tell the lowering process how to lower some basic mlir op to llvm ir.
    // like: mlir::ModuleOp -> llvm::Module
    mlir::registerBuiltinDialectTranslation(*module->getContext());

    // register the LLVM dialect interface 
    // this will tell the lowering process how to lower some LLVM mlir op to llvm ir.
    // like: llvm.addop -> llvm::Instruction 
    mlir::registerLLVMDialectTranslation(*module->getContext());

    
    auto llvmModule = mlir::translateModuleToLLVMIR(module, llvmContext);
    if (!llvmModule) {
        llvm::errs() << "Failed to emit LLVM IR\n";
        return nullptr;
    }
    
    // Initialize LLVM targets.
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();

    // Configure the LLVM Module
    auto tmBuilderOrError = llvm::orc::JITTargetMachineBuilder::detectHost();
    if (!tmBuilderOrError) {
        llvm::errs() << "Could not create JITTargetMachineBuilder\n";
        return nullptr;
    }

    auto tmOrError = tmBuilderOrError->createTargetMachine();
    if (!tmOrError) {
        llvm::errs() << "Could not create TargetMachine\n";
        return nullptr;
    }
    mlir::ExecutionEngine::setupTargetTripleAndDataLayout(llvmModule.get(),
                                                            tmOrError.get().get());
    auto optPipeline = mlir::makeOptimizingTransformer(
        /*optLevel=*/3, /*sizeLevel=*/0, /*targetMachine=*/nullptr);
    if (auto err = optPipeline(llvmModule.get())) {
        llvm::errs() << "Failed to optimize LLVM IR " << err << "\n";
        return nullptr;
    }
    return llvmModule;
}

int runJit(std::unique_ptr<llvm::LLVMContext> ctx, std::unique_ptr<llvm::Module> llvmModule) {
    // 1. Initialize the target and the assembly printer
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();

    // 2. create the instance of LLJIT
    auto jitOrErr = llvm::orc::LLJITBuilder().create();
    if (!jitOrErr) {
        llvm::errs() << "Failed to create JIT: "
                     << llvm::toString(jitOrErr.takeError()) << "\n";
        return -1;
    }
    auto jit = std::move(*jitOrErr);

    // 3. Wrap llvm::Module and its Context into a thread-safe module and incorporate JIT functionality.
    llvm::orc::ThreadSafeModule tsm(std::move(llvmModule), std::move(ctx));
    if (auto err = jit->addIRModule(std::move(tsm))) {
        llvm::errs() << "Failed to add IR module to JIT: "
                     << llvm::toString(std::move(err)) << "\n";
        return -1;
    }

    // 4. Search for the entry function "main"
    auto symOrErr = jit->lookup("main");
    if (!symOrErr) {
        llvm::errs() << "Failed to lookup 'main' function: "
                     << llvm::toString(symOrErr.takeError()) << "\n";
        return -1;
    }

    // 5. Modify the function signature and execute
    // The main function signature in the toy language is void()
    auto *mainFunc = symOrErr->toPtr<void()>();
    mainFunc();
    return 0;
}
int compileNative(std::unique_ptr<llvm::Module> llvmModule, llvm::StringRef outputFilename) {
    // lowerTollvm already called InitializeNativeTarget / InitializeNativeTargetAsmPrinter,
    // but calling them again is harmless.
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();

    // Triple and data layout are already set by lowerTollvm
    auto targetTriple = llvmModule->getTargetTriple();

    std::string error;
    auto *target = llvm::TargetRegistry::lookupTarget(targetTriple, error);
    if (!target) {
        llvm::errs() << "Failed to lookup target: " << error << "\n";
        return -1;
    }

    auto cpu = "generic";
    auto features = "";
    llvm::TargetOptions opt;
    auto targetMachine = target->createTargetMachine(targetTriple, cpu, features, opt, llvm::Reloc::PIC_);
    llvmModule->setDataLayout(targetMachine->createDataLayout());

    // Emit object file
    std::string objFilename = (outputFilename + ".o").str();
    std::error_code ec;
    llvm::raw_fd_ostream dest(objFilename, ec, llvm::sys::fs::OF_None);
    if (ec) {
        llvm::errs() << "Could not open file: " << ec.message() << "\n";
        return -1;
    }

    llvm::legacy::PassManager pass;
    if (targetMachine->addPassesToEmitFile(pass, dest, nullptr, llvm::CodeGenFileType::ObjectFile)) {
        llvm::errs() << "TargetMachine can't emit an object file\n";
        return -1;
    }

    pass.run(*llvmModule);
    dest.flush();

    // Link object file into executable using g++
    std::string cmd = "g++ " + objFilename + " -o " + outputFilename.str();
    int ret = system(cmd.c_str());
    if (ret != 0) {
        llvm::errs() << "Linking failed\n";
        return -1;
    }

    llvm::outs() << "Generated executable: " << outputFilename << "\n";
    return 0;
}

int main(int argc, char **argv) {
  mlir::registerPassManagerCLOptions();
  cl::ParseCommandLineOptions(
      argc, argv, "this is a tool for LucidNPU, it will convert the Toy Language to Toy dialect format");

  auto moduleAST = parseInputFile(inputFileName);
  if (!moduleAST) {
    llvm::errs() << "AST generation failed\n";
    return 1;
  }

  // 1. AST. Trace sends every artifact to stdout in pipeline order.
  const bool dumpTrace = emitStage == Stage::Trace;
  if (emitStage == Stage::AST || dumpTrace) {
    llvm::raw_ostream &output = dumpTrace ? llvm::outs() : llvm::errs();
    if (dumpTrace)
      output << "//===--- 1. AST ---===//\n";
    ASTDumper::getInstance().setOutput(output);
    ASTDumper::getInstance().Dump(moduleAST);
    if (emitStage == Stage::AST && !dumpTrace)
      return 0;
  }

  mlir::MLIRContext context;
  auto module = MLIRLowerProcess(context, moduleAST);
  if (!module) {
    llvm::errs() << "MLIR generation or lowering failed\n";
    return 1;
  }

  if (emitStage != Stage::None && emitStage != Stage::LLVMIR && !dumpTrace) {
    module->print(llvm::outs());
    llvm::outs() << "\n";
    return 0;
  }

  auto llvmContext = std::make_unique<llvm::LLVMContext>();
  auto llvmModule = lowerTollvm(*llvmContext, *module);
  if (!llvmModule) {
    llvm::errs() << "LLVM lowering failed\n";
    return 1;
  }

  // 8. LLVM IR, as distinct from the preceding LLVM dialect.
  if (dumpTrace)
    llvm::outs() << "\n//===--- 8. LLVM IR ---===//\n";
  if (emitStage == Stage::LLVMIR || dumpTrace) {
    llvmModule->print(llvm::outs(), nullptr);
    llvm::outs() << "\n";
    return 0;
  }

  if (runMode == RunMode::JIT)
    return runJit(std::move(llvmContext), std::move(llvmModule));
  return compileNative(std::move(llvmModule), "a.out");
}