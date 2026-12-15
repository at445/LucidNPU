// RUN: lucid-opt %s | FileCheck %s

// Gemmini-style target: 16x16 output-stationary array, 256 KiB scratchpad,
// 64 KiB accumulator, one DMA read/write pair, and a 16 B/cycle DRAM bus.
// CHECK: perf.target_def @gemmini16_os #perf.target<
// CHECK-SAME: target_name = "gemmini16_os"
// CHECK-SAME: frequency_mhz = 1000
// CHECK: #perf.sram<name = "spad", capacity_kib = 256
// CHECK: #perf.sram<name = "acc", capacity_kib = 64
// CHECK: #perf.executor<kind = "dma_read", count = 1
// CHECK: #perf.executor<kind = "dma_write", count = 1
// CHECK: #perf.executor<kind = "array", count = 1
// CHECK: #perf.link<kind = "dram_read_bus", count = 1, bytes_per_cycle = 16>
// CHECK: #perf.link<kind = "dram_write_bus", count = 1, bytes_per_cycle = 16>
perf.target_def @gemmini16_os #perf.target<
  version = 5,
  target_name = "gemmini16_os",
  frequency_mhz = 1000,
  memory_spaces = [
    #perf.sram<
      name = "spad",
      capacity_kib = 256, banks = 4,
      read_ports = 4, write_ports = 4,
      port_width_bytes = 16, row_width_bytes = 16, interleave = "low"
    >,
    #perf.sram<
      name = "acc",
      capacity_kib = 64, banks = 2,
      read_ports = 1, write_ports = 1,
      port_width_bytes = 64, row_width_bytes = 64, interleave = "low"
    >
  ],
  executors = [
    #perf.executor<
      kind = "dma_read", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1,
        fixed_latency_cycles = 33,
        max_outstanding = 8,
        bytes_per_burst = 64
      >
    >,
    #perf.executor<
      kind = "dma_write", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1,
        fixed_latency_cycles = 29,
        max_outstanding = 8,
        bytes_per_burst = 64
      >
    >,
    #perf.executor<
      kind = "array", count = 1,
      spaces = ["spad", "acc"],
      config = #perf.array<
        topology = "systolic",
        mesh_rows = 16, mesh_cols = 16,
        tile_rows = 1, tile_cols = 1,
        pe_latency_cycles = 1,
        input_skew = true,
        inter_tile_pipelined = true,
        acc_read_scale_cycles = 2,
        acc_read_act_cycles = 1,
        addr_setup_cycles = 38,
        bias_pour_cycles = 24
      >
    >
  ],
  links = [
    #perf.link<kind = "dram_read_bus", count = 1, bytes_per_cycle = 16>,
    #perf.link<kind = "dram_write_bus", count = 1, bytes_per_cycle = 16>
  ]
>
