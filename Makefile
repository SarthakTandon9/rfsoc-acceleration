# rfsoc-acceleration: C2 step core
MODEL ?= c2b
FMT ?= fast
K ?= 11
J ?= 0
CFG = $(MODEL)_$(FMT)_k$(K)_j$(J)
DIR = build/$(CFG)
PYTHON ?= python3
VERILATOR ?= verilator
SOURCES = source/c2_pkg.sv source/dsp_mac.sv source/row_pair.sv source/gate_cell.sv source/direction_array.sv source/attn_tail.sv source/c2_top.sv
param = $(shell $(PYTHON) -c "import json;print(json.load(open('$(DIR)/params.json'))['$(1)'])" 2>/dev/null || echo $(2))
GPARAMS = -GH=$(call param,H,82) -GL=$(call param,L,4) -GS=$(call param,S,4) -GK=$(K) -GJ=$(J) -GWB=$(call param,WB,6) \
	-GNSLOT=$(call param,NSLOT,128) -GSCHED_LEN=$(call param,SCHED_LEN,512) -GXF=$(call param,XF,15) -GPF=$(call param,PF,14) \
	-GGB=$(call param,GB,9) -GIB=$(call param,IB,11) -GCB=$(call param,CB,16) -GCF=$(call param,CF,12) -GCIB=$(call param,CIB,11) \
	-GHB=$(call param,HB,8) -GHF=$(call param,HF,7) -GEB=$(call param,EB,16) -GRB=$(call param,RB,12) -GWBP=$(call param,WB_PROJ,8) \
	-GVF=$(call param,VF,15) -GSF=$(call param,SF,15) -GLRW=$(call param,LRW,16) -GXSH0=$(call param,XSH0,4) -GXSH1=$(call param,XSH1,4) -GFC_B=$(call param,FC_B_FIXED,0) -GROM_DIR='"$(DIR)"'
VFLAGS ?= --binary --timing -sv -Wno-fatal -Wno-SHORTREAL -j 4

.PHONY: gen test lint sweep clean help
help:
	@echo "make gen MODEL=c2b FMT=fast K=11 J=0   generate ROMs/schedule/tables/vectors into $(DIR)"
	@echo "make test ...                           Verilator: every window exact vs the reference; prints cycles"
	@echo "make lint ...                           Verilator lint of c2_top"
	@echo "make sweep                              precision study tables"
gen:
	$(PYTHON) -W ignore scripts/gen/gen.py --model $(MODEL) --format $(FMT) --k $(K) --j $(J)
$(DIR)/sim/Vc2_top_tb: $(SOURCES) testbench/c2_top_tb.sv Makefile $(DIR)/params.json
	@mkdir -p $(DIR)/sim
	$(VERILATOR) $(VFLAGS) $(GPARAMS) --Mdir $(DIR)/sim $(SOURCES) testbench/c2_top_tb.sv --top-module c2_top_tb
test: $(DIR)/sim/Vc2_top_tb
	$(DIR)/sim/Vc2_top_tb
lint:
	$(VERILATOR) --lint-only --timing -Wno-fatal $(GPARAMS) $(SOURCES) --top-module c2_top
sweep:
	$(PYTHON) -W ignore scripts/ref/precision_sweep.py --models c2b c2a c2c
clean:
	rm -rf build
# ---- Vivado (Linux, 2022.2): out-of-context synthesis; CFG names the build directory
CFG ?= $(CFG_DEFAULT)
CFG_DEFAULT = $(MODEL)_$(FMT)_k$(K)_j$(J)
TOP ?= c2_top
PERIOD ?= 3.333
RUN ?= s1
PRIM ?= 0
VIVADO ?= vivado
.PHONY: synth
synth:
	@command -v $(VIVADO) >/dev/null || { echo 'Run on Linux with Vivado 2022.2'; exit 127; }
	@mkdir -p build/$(CFG)/logs
	C2_CFG=$(CFG) C2_TOP=$(TOP) C2_PERIOD=$(PERIOD) C2_RUN=$(RUN) C2_PRIM=$(PRIM) $(VIVADO) -mode batch -source scripts/vivado/synth.tcl -log build/$(CFG)/logs/$(RUN)_$(TOP)_synth.log -journal build/$(CFG)/logs/$(RUN)_$(TOP)_synth.jou
