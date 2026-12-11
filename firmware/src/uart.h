#pragma once
#include <stdarg.h>
#include <stdint.h>

void uart_init(void);
void uart_putc(char c);
void uart_puts(const char* s);
/* Minimal printf: %d %u %x %s %c %%, optional '-' / '0' flags and width; 'l' accepted (32-bit only). */
void uart_printf(const char* fmt, ...);
