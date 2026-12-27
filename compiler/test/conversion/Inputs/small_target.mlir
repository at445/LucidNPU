// Tiny on-chip memory target fixture (SPAD 4 KiB / 16B rows = 256 rows,
// ACC 1 KiB / 64B rows = 16 rows) used to test capacity overflow and
// fragmentation without huge tile sizes.
perf.target_def @tiny_npu #perf.target<
  version = 5,
  target_name = "tiny_npu",
  frequency_mhz = 1000,
  memory_spaces = [
    #perf.sram<
      name = "spad", capacity_kib = 4, banks = 2,
      read_ports = 2, write_ports = 2,
      port_width_bytes = 16, row_width_bytes = 16, interleave = "low"
    >,
    #perf.sram<
      name = "acc", capacity_kib = 1, banks = 1,
      read_ports = 1, write_ports = 1,
      port_width_bytes = 64, row_width_bytes = 64, interleave = "low"
    >
  ],
  executors = [
    #perf.executor<
      kind = "dma_read", count = 1, spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1, fixed_latency_cycles = 10,
        max_outstanding = 4, bytes_per_burst = 16
      >
    >,
    #perf.executor<
      kind = "dma_write", count = 1, spaces = ["spad", "acc"],
      config = #perf.dma<
        read_ports = 1, write_ports = 1, fixed_latency_cycles = 10,
        max_outstanding = 4, bytes_per_burst = 16
      >
    >,
    #perf.executor<
      kind = "array", count = 1, spaces = ["spad", "acc"],
      config = #perf.array<
        topology = "systolic", mesh_rows = 16, mesh_cols = 16,
        tile_rows = 1, tile_cols = 1, pe_latency_cycles = 1,
        input_skew = true, inter_tile_pipelined = true,
        acc_read_scale_cycles = 1, acc_read_act_cycles = 1,
        addr_setup_cycles = 1, bias_pour_cycles = 1
      >
    >
  ],
  links = [
    #perf.link<kind = "dram_read_bus", count = 1, bytes_per_cycle = 16>,
    #perf.link<kind = "dram_write_bus", count = 1, bytes_per_cycle = 16>
  ]
>
