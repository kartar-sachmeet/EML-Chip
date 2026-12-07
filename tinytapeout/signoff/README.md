# GF180 physical signoff at 20 MHz

The routed layout passed setup, hold, slew, capacitance and fanout checks at all nine GF180 corners. Worst setup slack was 3.4996 ns and worst hold slack was 0.1170 ns. TritonRoute, Magic DRC, antenna checks and Netgen LVS reported zero violations.

All 12 local Tiny Tapeout prechecks passed, including the KLayout GF180 rule deck, the pin template and the powered Verilog syntax check. The local PDK revision was `54435919`. The `ttgf26c` hosted precheck specifies `e8daeda7`.

The checkpoint contains the final cell placement, electrical repairs and routing guides. Run the following in the project's LibreLane 3.0.14 environment to regenerate detailed routing, GDS, extraction and signoff. Use a new output directory.

    python3 recheck.py /path/to/new-run --pdk-root /path/containing/gf180mcuD

The input directory records the exact RTL, floorplan template and cell exclusions used for this layout. Changes to the RTL or floorplan require a new physical implementation. The existing GDS and the gate-level regression results are in [the local release bundle](../../layouts/tinytapeout/signoff-20MHz/README.md).

The SHA-256 of the verified GDS is `f6a3941cf97c138c80000515c0acc93391b7930b21f99fc41d90e0ebf77e0a36`.
