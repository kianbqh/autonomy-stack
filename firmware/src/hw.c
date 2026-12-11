#include "hw.h"

void hw_timestamp_init(void) {
  /* TIMER1: free-running timestamp source, no interrupt. */
  TIMER_CTRL(TIMER1_BASE) = 0;
  TIMER_RELOAD(TIMER1_BASE) = 0xFFFFFFFFu;
  TIMER_VALUE(TIMER1_BASE) = 0xFFFFFFFFu;
  TIMER_CTRL(TIMER1_BASE) = 1u;
}

void hw_sample_timer_start(uint32_t sample_hz) {
  /* TIMER0: periodic sample interrupt ("ADC data ready"). */
  TIMER_CTRL(TIMER0_BASE) = 0;
  TIMER_RELOAD(TIMER0_BASE) = SYSCLK_HZ / sample_hz - 1u;
  TIMER_VALUE(TIMER0_BASE) = SYSCLK_HZ / sample_hz - 1u;
  TIMER_INTCLR(TIMER0_BASE) = 1u;
  /* Priority 0xC0: below configMAX_SYSCALL_INTERRUPT_PRIORITY (0xA0) so the ISR may use FromISR APIs. */
  NVIC_IPR_BYTE(TIMER0_IRQn) = 0xC0;
  NVIC_ISER0 = 1u << TIMER0_IRQn;
  TIMER_CTRL(TIMER0_BASE) = 1u | (1u << 3);
}

void hw_watchdog_init(uint32_t timeout_ms) {
  WDOG_LOCK = WDOG_UNLOCK_KEY;
  WDOG_LOAD = (SYSCLK_HZ / 1000u) * timeout_ms;
  WDOG_CTRL = 3u; /* interrupt (NMI) on first expiry, reset on second */
  WDOG_LOCK = 0;
}

void hw_watchdog_feed(void) {
  WDOG_LOCK = WDOG_UNLOCK_KEY;
  WDOG_INTCLR = 1u; /* clears interrupt and reloads the counter */
  WDOG_LOCK = 0;
}

/* ARM semihosting SYS_EXIT_EXTENDED: ends the QEMU process with an exit code. */
void semihost_exit(int code) {
  uint32_t block[2] = {0x20026u /* ADP_Stopped_ApplicationExit */, (uint32_t)code};
  register uint32_t r0 __asm__("r0") = 0x20u;
  register uint32_t* r1 __asm__("r1") = block;
  __asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
  for (;;) {
  }
}
