/* MPS2-AN385 (Cortex-M3) peripheral map, as emulated by QEMU `-M mps2-an385`. */
#pragma once
#include <stdint.h>

#define REG32(addr) (*(volatile uint32_t*)(addr))

#define SYSCLK_HZ 25000000u

/* CMSDK APB UART0 */
#define UART0_BASE 0x40004000u
#define UART_DATA(b) REG32((b) + 0x000)
#define UART_STATE(b) REG32((b) + 0x004)
#define UART_CTRL(b) REG32((b) + 0x008)
#define UART_BAUDDIV(b) REG32((b) + 0x010)

/* CMSDK APB timers (32-bit down counters clocked at SYSCLK) */
#define TIMER0_BASE 0x40000000u
#define TIMER1_BASE 0x40001000u
#define TIMER_CTRL(b) REG32((b) + 0x000)   /* bit0 enable, bit3 IRQ enable */
#define TIMER_VALUE(b) REG32((b) + 0x004)
#define TIMER_RELOAD(b) REG32((b) + 0x008)
#define TIMER_INTCLR(b) REG32((b) + 0x00C)
#define TIMER0_IRQn 8

/* CMSDK APB watchdog (interrupt -> NMI, second expiry -> system reset) */
#define WDOG_BASE 0x40008000u
#define WDOG_LOAD REG32(WDOG_BASE + 0x000)
#define WDOG_VALUE REG32(WDOG_BASE + 0x004)
#define WDOG_CTRL REG32(WDOG_BASE + 0x008)  /* bit0 INTEN, bit1 RESEN */
#define WDOG_INTCLR REG32(WDOG_BASE + 0x00C)
#define WDOG_LOCK REG32(WDOG_BASE + 0xC00)
#define WDOG_UNLOCK_KEY 0x1ACCE551u

/* Cortex-M3 core */
#define NVIC_ISER0 REG32(0xE000E100u)
#define NVIC_IPR_BYTE(n) (*(volatile uint8_t*)(0xE000E400u + (n)))
#define SCB_VTOR REG32(0xE000ED08u)

/* Free-running timestamp: TIMER1 counts down from 0xFFFFFFFF at 25 MHz (40 ns / tick). */
static inline uint32_t ts_now(void) { return 0xFFFFFFFFu - TIMER_VALUE(TIMER1_BASE); }
#define TS_TICKS_PER_US (SYSCLK_HZ / 1000000u)

void hw_timestamp_init(void);
void hw_sample_timer_start(uint32_t sample_hz);
void hw_watchdog_init(uint32_t timeout_ms);
void hw_watchdog_feed(void);
void semihost_exit(int code);
