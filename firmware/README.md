# Real-time IMU front end

I built this FreeRTOS module to explore what happens between a sensor interrupt and the EKF: queueing, fixed-point filtering, priority scheduling and recovery when a task stops reporting. It runs on QEMU's MPS2-AN385 Cortex-M3 model, alongside the existing `fusion_core` simulator and filter.

The default experiment samples a synthetic accelerometer at 1 kHz. A separate 100 Hz replay takes the simulator's accelerometer trace through the compiled firmware, checks every output against a Python Q14 model, and feeds the stream into the shared EKF. These are synthetic sensor experiments on an emulated MCU; no physical sensor or board was used.

## Run

From the repository root on Ubuntu 24.04 or WSL:

```bash
sudo apt-get update
sudo apt-get install --no-install-recommends -y gcc-arm-none-eabi libnewlib-arm-none-eabi libnewlib-dev qemu-system-arm make gcc
python3 -m venv .venv-firmware
source .venv-firmware/bin/activate
python -m pip install -r firmware/requirements-test.txt
make -C firmware test
python firmware/tools/imu_bridge.py run --seed 0 --duration 20
PYTHONPATH=. python -m pytest --capture=sys -q firmware/tests
```

`make test` runs 17 native C tests, a 15-second QEMU pipeline and a watchdog fault injection. The four Python tests include an actual six-second QEMU replay. The root CI workflow runs the same firmware checks as a separate job. `make -C firmware run` and `make -C firmware run-fault` expose the normal and fault UART streams directly.

## Pipeline

```text
TIMER0 ISR → q_isr → AccelTask (priority 6) → q_filter → FilterTask (priority 5)
TempTask (priority 3, every 10 ms) ──────────→ q_filter
WatchdogTask checks four task heartbeats every 200 ms → CMSDK watchdog
LoggerTask reports queue drops, latency histograms, CPU share and stack headroom
```

The accelerometer uses a Q14 Butterworth low-pass; temperature uses a Q15 exponential average. A free-running 25 MHz timer timestamps the ISR and tasks. The default experiment spends five seconds each at baseline, with an always-runnable low-priority task, then with an additional priority-4 task that occupies the CPU for 2 ms before sleeping for 5 ms. The latter can preempt the temperature task but not the accelerometer or filter.

For the bridge, `tools/imu_bridge.py` generates an int16 acceleration header from `fusion_core.sim.RobotSim`, compiles a 10 Hz low-pass for the 100 Hz trace, parses the UART stream and calls `fusion_core.ekf.EKF` with raw, filtered and true acceleration. Gyroscope, wheel odometry and GPS remain identical across those comparisons.

## Local measurements

These results were measured on 11 December 2026 using GCC Arm 13.2.1, QEMU 8.2.2 and FreeRTOS V11.1.0 in local WSL2. [Environment, source and artifact hashes](results/local-20261211/environment.json) identify the run.

All latency values below are **QEMU virtual time** with `-icount shift=3,align=off,sleep=off`. QEMU is not cycle-accurate, so these are scheduling observations rather than physical Cortex-M3 timing. Percentiles come from fixed-width histograms: 0.2 µs bins for ISR-to-task/output and 10 µs bins for temperature jitter; the reported percentiles use bin upper edges.

| 1 kHz, five seconds per phase | Baseline | Low-priority load | Additional priority-4 bursts |
|---|---:|---:|---:|
| ISR → task p99 | 3.56 µs | 3.56 µs | 3.76 µs |
| ISR → filtered output p99 | 13.24 µs | 13.24 µs | 13.28 µs |
| Temperature wake-up jitter p99 | 0 µs | 0 µs | 2019.96 µs |

The run processed **15,000/15,000 accelerometer samples with zero queue drops**. Noise-power reduction was 9.7 dB for acceleration and 12.6 dB for temperature, compared with the corresponding filtered clean signals. [Original pipeline UART](results/local-20261211/run.log).

The fault run suspended the temperature task at 6001 ms. The heartbeat monitor detected the missing check-in at 6400 ms, stopped feeding the watchdog, and the watchdog generated NMI at 6700 ms before resetting the emulated SoC. The next boot reported recovery and exited successfully. [Fault and recovery UART](results/local-20261211/fault.log).

| 20-second, seed-0 simulator replay | Result |
|---|---:|
| Unique accelerometer samples | 2,000/2,000 |
| Firmware vs Python fixed-point mismatches | 0 |
| Raw acceleration RMSE | 0.150736 m/s² |
| Firmware-filtered acceleration RMSE | 0.084446 m/s² |
| Acceleration error reduction | 43.98% |
| EKF position RMSE, raw acceleration | 0.712595 m |
| EKF position RMSE, filtered acceleration | 0.711686 m |
| EKF position RMSE, true-acceleration oracle | 0.712694 m |

The acceleration error falls substantially while position RMSE changes by less than 1 mm in this single drive. This does not establish a localization improvement: wheel odometry and GPS dominate this comparison. [Bridge metrics](results/local-20261211/imu_bridge_result.json) and [complete UART](results/local-20261211/firmware_uart.log) retain the measured values.

The native filter tests passed 17/17, with at most 5 LSB difference against a double-precision reference over 20,000 random samples. The four Python tests also passed without skips. The normal firmware has 20,908 bytes of text, 84 bytes of initialized data and 77,160 bytes of BSS; these sections include the RTOS heap and latency histograms. [Full local test output](results/local-20261211/make-test.log).

## Replay corrections

The first local run of the supplied replay produced one bit mismatch and 2,500 samples for a 2,000-sample trace. Holding the final input kept filtering and overwrote the final output; the timer now stops after the finite trace and acceptance requires the exact sample count. Keeping the replay core active also removes the observed SysTick/100 Hz timer drift with QEMU 8.2 `icount` and WFI. The default 1 kHz experiment still uses WFI while idle. This replay setting is part of the emulation protocol, not a power measurement.

The bridge now checks QEMU's exit code and records the trace-header and firmware hashes. The QEMU Python test asserts exact sample coverage as well as bit equality. [The original failed result](results/local-20261211/failed-original/imu_bridge_result.json) is retained separately; the supplied build-box log in `docs/` is reference material, not a local measurement.

FreeRTOS kernel sources are vendored under `third_party/FreeRTOS-Kernel` with their MIT license and version marker. The remaining code includes the vector table, fault register dump, UART/timer/watchdog drivers, fixed-point filters, sensor model and histogram statistics.
