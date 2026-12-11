# Build:  make            -> build/firmware.elf
#         make FAULT=1    -> build/firmware_fault.elf (deadlocked task -> hardware watchdog reset)
#         make run | make run-fault | make test | make host-test
CROSS   ?= arm-none-eabi-
CC       = $(CROSS)gcc
SIZE     = $(CROSS)size
QEMU    ?= qemu-system-arm
RTOS     = third_party/FreeRTOS-Kernel
BUILD    = build$(if $(IMU_TRACE_HEADER),/imu,)
FAULT   ?= 0
RUN_SECONDS ?= 15
ELF      = $(BUILD)/firmware$(if $(filter 1,$(FAULT)),_fault,).elf

SRCS = src/startup.c src/main.c src/hw.c src/uart.c src/fixed_filter.c src/stats.c src/sensor_sim.c \
       $(RTOS)/tasks.c $(RTOS)/queue.c $(RTOS)/list.c $(RTOS)/timers.c $(RTOS)/event_groups.c \
       $(RTOS)/portable/GCC/ARM_CM3/port.c $(RTOS)/portable/MemMang/heap_4.c

CFLAGS  = -mcpu=cortex-m3 -mthumb -O2 -g -std=c11 -Wall -Wextra -Wno-unused-parameter \
          -ffunction-sections -fdata-sections -fno-common \
          -Isrc -I$(RTOS)/include -I$(RTOS)/portable/GCC/ARM_CM3 \
          -DFAULT_INJECT=$(FAULT) -DRUN_SECONDS=$(RUN_SECONDS)
ifdef IMU_TRACE_HEADER
CFLAGS += -DIMU_TRACE=1 -DIMU_TRACE_HEADER='"$(abspath $(IMU_TRACE_HEADER))"'
endif
LDFLAGS = -T linker/mps2_an385.ld -nostartfiles -Wl,--gc-sections -Wl,-Map=$(ELF:.elf=.map) \
          --specs=nano.specs --specs=nosys.specs -lm

# icount: deterministic virtual time, 2^3 ns per instruction (~125 MIPS); sleep=off lets idle time skip ahead.
QEMU_FLAGS = -M mps2-an385 -nographic -monitor none -serial stdio \
             -semihosting-config enable=on,target=native -icount shift=3,align=off,sleep=off

OBJS = $(patsubst %.c,$(BUILD)/obj$(FAULT)/%.o,$(SRCS))

all: $(ELF)

$(BUILD)/obj$(FAULT)/%.o: %.c src/FreeRTOSConfig.h $(IMU_TRACE_HEADER)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(ELF): $(OBJS) linker/mps2_an385.ld
	$(CC) $(CFLAGS) $(OBJS) $(LDFLAGS) -o $@
	$(SIZE) $@

run: all
	$(QEMU) $(QEMU_FLAGS) -kernel $(ELF)

run-fault:
	$(MAKE) FAULT=1 run

# Integration tests in QEMU (pipeline + watchdog recovery)
test: host-test
	bash ./scripts/qemu_test.sh

# Host unit tests for the pure-C modules (filters, stats, sensor model)
host-test:
	@mkdir -p $(BUILD)/host
	cc -O2 -std=c11 -Wall -Wextra -Isrc tests/host/test_main.c src/fixed_filter.c src/stats.c src/sensor_sim.c \
	   -lm -o $(BUILD)/host/unit_tests
	./$(BUILD)/host/unit_tests

clean:
	rm -rf $(BUILD)

.PHONY: all run run-fault test host-test clean
