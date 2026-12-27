// Fragmentation-test target: SPAD 1 KiB total = 128 rows (8B per row).
perf.target_def @frag_npu #perf.target<
  version = 5, target_name = "frag_npu", frequency_mhz = 1000,
  memory_spaces = [
    #perf.sram<name = "spad", capacity_kib = 1, banks = 1, read_ports = 1, write_ports = 1, port_width_bytes = 8, row_width_bytes = 8, interleave = "low">,
    #perf.sram<name = "acc", capacity_kib = 64, banks = 1, read_ports = 1, write_ports = 1, port_width_bytes = 64, row_width_bytes = 64, interleave = "low">
  ],
  executors = [
    #perf.executor<kind = "dma_read", count = 1, spaces = ["spad", "acc"], config = #perf.dma<read_ports = 1, write_ports = 1, fixed_latency_cycles = 1, max_outstanding = 1, bytes_per_burst = 8>>,
    #perf.executor<kind = "dma_write", count = 1, spaces = ["spad", "acc"], config = #perf.dma<read_ports = 1, write_ports = 1, fixed_latency_cycles = 1, max_outstanding = 1, bytes_per_burst = 8>>,
    #perf.executor<kind = "array", count = 1, spaces = ["spad", "acc"], config = #perf.array<
      topology = "systolic", mesh_rows = 16, mesh_cols = 16, tile_rows = 1, tile_cols = 1,
      pe_latency_cycles = 1, input_skew = true, inter_tile_pipelined = true,
      acc_read_scale_cycles = 1, acc_read_act_cycles = 1, addr_setup_cycles = 1, bias_pour_cycles = 1>>
  ],
  links = [#perf.link<kind = "dram_read_bus", count = 1, bytes_per_cycle = 8>]
>
