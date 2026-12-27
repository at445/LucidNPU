// When no -target-file is passed, CapacityPlan finds perf.target_def inline in
// the module and uses its geometry (here SPAD row_width=32, ACC row_width=128).
// RUN: lucid-opt %s --promote --capacity-plan | FileCheck %s

module {
  perf.target_def @custom #perf.target<
    version = 5, target_name = "custom", frequency_mhz = 1000,
    memory_spaces = [
      #perf.sram<
        name = "spad", capacity_kib = 16, banks = 1,
        read_ports = 1, write_ports = 1,
        port_width_bytes = 32, row_width_bytes = 32, interleave = "low"
      >,
      #perf.sram<
        name = "acc", capacity_kib = 8, banks = 1,
        read_ports = 1, write_ports = 1,
        port_width_bytes = 128, row_width_bytes = 128, interleave = "low"
      >
    ],
    executors = [
      #perf.executor<
        kind = "dma_read", count = 1, spaces = ["spad", "acc"],
        config = #perf.dma<read_ports = 1, write_ports = 1, fixed_latency_cycles = 1, max_outstanding = 1, bytes_per_burst = 32>
      >,
      #perf.executor<
        kind = "dma_write", count = 1, spaces = ["spad", "acc"],
        config = #perf.dma<read_ports = 1, write_ports = 1, fixed_latency_cycles = 1, max_outstanding = 1, bytes_per_burst = 32>
      >,
      #perf.executor<
        kind = "array", count = 1, spaces = ["spad", "acc"],
        config = #perf.array<
          topology = "systolic", mesh_rows = 16, mesh_cols = 16, tile_rows = 1, tile_cols = 1,
          pe_latency_cycles = 1, input_skew = true, inter_tile_pipelined = true,
          acc_read_scale_cycles = 1, acc_read_act_cycles = 1, addr_setup_cycles = 1, bias_pour_cycles = 1
        >
      >
    ],
    links = [#perf.link<kind = "dram_read_bus", count = 1, bytes_per_cycle = 32>]
  >

  func.func @f(%A: memref<16x32xi8>, %B: memref<32x16xi8>, %C: memref<16x16xi32>) {
    linalg.matmul ins(%A, %B : memref<16x32xi8>, memref<32x16xi8>)
        outs(%C : memref<16x16xi32>)
    return
  }
}

// A 16*32=512B / 32 = 16 rows; B 512B / 32 = 16 rows -> SPAD peak 32 rows (cap 512 rows).
// C 1024B / 128 = 8 rows -> ACC peak 8 rows (cap 64 rows).
// CHECK-LABEL: Function @f: CapacityPlan: spaces=2
// CHECK: space=acc peak_rows=8 capacity_rows=64
// CHECK: space=spad peak_rows=32 capacity_rows=512
