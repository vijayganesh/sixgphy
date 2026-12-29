SIM ?= verilator
TOPLEVEL_LANG ?= verilog

VERILOG_SOURCES += $(PWD)/crc24a_axis.v
TOPLEVEL = crc24a_axis
MODULE = tb_crc24a

include $(shell cocotb-config --makefiles)/Makefile.sim
