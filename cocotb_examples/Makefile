SIM ?= icarus
TOPLEVEL_LANG ?= verilog
WAVES ?= 0

VEC_DIR ?= .
# The repo folder is the package, so its parent must be on the path (folder name: sixgphy)
export PYTHONPATH := $(abspath $(CURDIR)/../..):$(CURDIR):$(PYTHONPATH)
POLY_SEL ?= $(shell python3 -c "import json,os; m=json.load(open(os.path.join('$(VEC_DIR)','manifest.json'))); p=next((s.get('poly','24A') for s in m['stages'] if s['stage']=='B01_CRC'),'24A'); print({'16':0,'24A':1,'24B':2}.get(p,1))" 2>/dev/null || echo 1)
COMPILE_ARGS += -Pcrc24a_axis.POLY_SEL=$(POLY_SEL)

VERILOG_SOURCES += $(CURDIR)/crc24a_axis.v
TOPLEVEL = crc24a_axis
COCOTB_TEST_MODULES = tb_crc24a
MODULE = tb_crc24a

include $(shell cocotb-config --makefiles)/Makefile.sim
