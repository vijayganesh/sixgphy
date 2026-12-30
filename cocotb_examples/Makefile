SIM ?= icarus
TOPLEVEL_LANG ?= verilog
WAVES ?= 0

VERILOG_SOURCES += $(CURDIR)/crc24a_axis.v
TOPLEVEL = crc24a_axis
COCOTB_TEST_MODULES = tb_crc24a
MODULE = tb_crc24a

include $(shell cocotb-config --makefiles)/Makefile.sim
