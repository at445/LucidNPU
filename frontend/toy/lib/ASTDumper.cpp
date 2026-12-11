#include "ASTDumper.h"

namespace lucid_frontend { namespace toy {

void ASTDumper::Dump(ModuleAST *module) {
  curIndent = 0;
  visitor(module);
}

void ASTDumper::visitPrototype(PrototypeAST *proto) {
  INDENT();
  *os << "Proto '" << proto->getName() << "' " << loc(proto) << "\n";
  os->indent(2 * curIndent);
  *os << "Params: [";
  llvm::interleaveComma(proto->getArgs(), *os,
                        [&](auto &arg) { *os << arg->getName(); });
  *os << "]\n";
}

void ASTDumper::visitFunction(FunctionAST *func) {
  INDENT();
  *os << "Function \n";
  visitor(func->getProto());

  INDENT();
  *os << "Block {\n";
  for (auto *stmt : func->getBody())
    visitor(stmt);
  os->indent(2 * curIndent);
  *os << "} // Block\n";
}

void ASTDumper::visitModule(ModuleAST *module) {
  INDENT();
  *os << "Module:\n";
  for (auto *f : *module)
    visitor(f);
}

void ASTDumper::visitVarDecl(VarDeclStmtAST *stmt) {
  INDENT();
  *os << "VarDecl " << stmt->getName();
  *os << ": ";
  printType(stmt->getType());
  *os << " " << loc(stmt) << "\n";

  Indent level_(curIndent);
  visitor(stmt->getInitVal());
}

void ASTDumper::visitReturn(ReturnStmtAST *stmt) {
  INDENT();
  *os << "Return\n";
  {
    Indent level_(curIndent);
    if (stmt->getExpr().has_value()) {
      visitor(*stmt->getExpr());
    } else {
      INDENT();
      *os << "(void)\n";
    }
  }
}

void ASTDumper::visitExprStmt(ExprStmtAST *stmt) {
  INDENT();
  *os << "ExprStmt " << loc(stmt) << "\n";
  {
    Indent level_(curIndent);
    visitor(stmt->getExpr());
  }
}

void ASTDumper::visitNumber(NumberExprAST *expr) {
  INDENT();
  *os << expr->getValue() << " " << loc(expr) << "\n";
}

void ASTDumper::printLit(ExprAST *litOrNum) {
  if (auto *num = llvm::dyn_cast<NumberExprAST>(litOrNum)) {
    *os << num->getValue();
    return;
  }
  auto *literal = llvm::cast<LiteralExprAST>(litOrNum);

  *os << "<";
  llvm::interleaveComma(literal->getDims(), *os);
  *os << ">";

  *os << "[ ";
  llvm::interleaveComma(literal->getValues(), *os,
                        [&](auto &elt) { printLit(elt); });
  *os << "]";
}

void ASTDumper::visitLiteral(LiteralExprAST *expr) {
  INDENT();
  *os << "Literal: ";
  printLit(expr);
  *os << " " << loc(expr) << "\n";
}

void ASTDumper::visitVariable(VariableExprAST *expr) {
  INDENT();
  *os << "var: " << expr->getName() << " " << loc(expr) << "\n";
}

void ASTDumper::visitBinary(BinaryExprAST *expr) {
  INDENT();
  *os << "BinOp: " << expr->getOp() << " " << loc(expr) << "\n";
  {
    Indent level_(curIndent);
    visitor(expr->getLHS());
    visitor(expr->getRHS());
  }
}

void ASTDumper::visitFunctionCall(CallExprAST *expr) {
  INDENT();
  *os << "Call '" << expr->getCallee() << "' [ " << loc(expr) << "\n";
  {
    Indent level_(curIndent);
    for (auto *arg : expr->getArgs()) {
      visitor(arg);
    }
  }
  INDENT();
  *os << "]\n";
}

void ASTDumper::visitPrint(PrintExprAST *expr) {
  INDENT();
  *os << "Print [ " << loc(expr) << "\n";
  {
    Indent level_(curIndent);
    visitor(expr->getArg());
  }
  INDENT();
  *os << "]\n";
}

void ASTDumper::visitTranspose(TransposeExprAST *expr) {
  INDENT();
  *os << "Transpose [ " << loc(expr) << "\n";
  {
    Indent level_(curIndent);
    visitor(expr->getArg());
  }
  INDENT();
  *os << "]\n";
}

void ASTDumper::printType(std::optional<VarType *> type) {
  *os << "<";
  if (type && *type)
    llvm::interleaveComma((*type)->shape, *os);
  *os << ">";
}

}} // namespace lucid_frontend::toy
