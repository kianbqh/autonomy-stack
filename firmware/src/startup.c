/* Minimal Cortex-M3 startup: vector table, .data/.bss init, fault handlers. */
#include <stdint.h>

#include "uart.h"

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;
extern int main(void);
extern void vPortSVCHandler(void);
extern void xPortPendSVHandler(void);
extern void xPortSysTickHandler(void);
extern void TIMER0_IRQHandler(void);
extern void NMI_Handler(void);

void Reset_Handler(void) {
  uint32_t* src = &_sidata;
  for (uint32_t* dst = &_sdata; dst < &_edata;) *dst++ = *src++;
  for (uint32_t* dst = &_sbss; dst < &_ebss;) *dst++ = 0;
  main();
  for (;;) {
  }
}

static void fault(const char* name) {
  uart_puts("\n*** FAULT: ");
  uart_puts(name);
  uart_puts("\n");
  for (;;) {
  }
}
/* Prints the stacked PC/LR and fault status registers, then hangs (the watchdog will reset us). */
void HardFault_C(uint32_t* frame) {
  uart_printf("\n*** FAULT: HardFault pc=0x%x lr=0x%x BFAR=0x%x CFSR=0x%x HFSR=0x%x\n", frame[6], frame[5], *(volatile uint32_t*)0xE000ED38u,
              *(volatile uint32_t*)0xE000ED28u, *(volatile uint32_t*)0xE000ED2Cu);
  for (;;) {
  }
}
__attribute__((naked)) void HardFault_Handler(void) {
  __asm__ volatile(
      "tst lr, #4\n"
      "ite eq\n"
      "mrseq r0, msp\n"
      "mrsne r0, psp\n"
      "b HardFault_C\n");
}
void MemManage_Handler(void) { fault("MemManage"); }
void BusFault_Handler(void) { fault("BusFault"); }
void UsageFault_Handler(void) { fault("UsageFault"); }
void Default_Handler(void) { fault("unexpected IRQ"); }

__attribute__((section(".isr_vector"), used)) void (*const g_vectors[16 + 32])(void) = {
    (void (*)(void))(&_estack),
    Reset_Handler,
    NMI_Handler,
    HardFault_Handler,
    MemManage_Handler,
    BusFault_Handler,
    UsageFault_Handler,
    0, 0, 0, 0,
    vPortSVCHandler,
    Default_Handler, /* DebugMon */
    0,
    xPortPendSVHandler,
    xPortSysTickHandler,
    /* external IRQs 0..31 */
    Default_Handler, Default_Handler, Default_Handler, Default_Handler, /* 0-3 UART RX/TX */
    Default_Handler, Default_Handler, Default_Handler, Default_Handler, /* 4-7 */
    TIMER0_IRQHandler,                                                  /* 8 TIMER0 */
    Default_Handler,                                                    /* 9 TIMER1 */
    Default_Handler, Default_Handler, Default_Handler, Default_Handler,
    Default_Handler, Default_Handler, Default_Handler, Default_Handler,
    Default_Handler, Default_Handler, Default_Handler, Default_Handler,
    Default_Handler, Default_Handler, Default_Handler, Default_Handler,
    Default_Handler, Default_Handler, Default_Handler, Default_Handler,
    Default_Handler, Default_Handler,
};
