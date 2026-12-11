#include "uart.h"

#include "hw.h"

void uart_init(void) {
  UART_BAUDDIV(UART0_BASE) = 16;
  UART_CTRL(UART0_BASE) = 1; /* TX enable */
}

void uart_putc(char c) {
  while (UART_STATE(UART0_BASE) & 1u) { /* TX buffer full */
  }
  UART_DATA(UART0_BASE) = (uint32_t)(unsigned char)c;
}

void uart_puts(const char* s) {
  while (*s) {
    if (*s == '\n') uart_putc('\r');
    uart_putc(*s++);
  }
}

static void put_num(uint32_t v, int neg, int base, int width, char pad, int left) {
  char buf[12];
  int n = 0;
  do {
    uint32_t d = v % (uint32_t)base;
    buf[n++] = (char)(d < 10 ? '0' + d : 'a' + d - 10);
    v /= (uint32_t)base;
  } while (v);
  if (neg) buf[n++] = '-';
  int len = n;
  if (!left)
    while (width-- > len) uart_putc(pad);
  while (n) uart_putc(buf[--n]);
  if (left)
    while (width-- > len) uart_putc(' ');
}

static void put_str(const char* s, int width, int left) {
  int len = 0;
  while (s[len]) ++len;
  if (!left)
    while (width-- > len) uart_putc(' ');
  uart_puts(s);
  if (left)
    while (width-- > len) uart_putc(' ');
}

void uart_printf(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  for (; *fmt; ++fmt) {
    if (*fmt != '%') {
      if (*fmt == '\n') uart_putc('\r');
      uart_putc(*fmt);
      continue;
    }
    ++fmt;
    char pad = ' ';
    int width = 0, left = 0;
    if (*fmt == '-') { left = 1; ++fmt; }
    if (*fmt == '0') { pad = '0'; ++fmt; }
    while (*fmt >= '0' && *fmt <= '9') width = width * 10 + (*fmt++ - '0');
    while (*fmt == 'l') ++fmt;
    switch (*fmt) {
      case 'd': {
        int32_t v = va_arg(ap, int32_t);
        put_num(v < 0 ? (uint32_t)(-v) : (uint32_t)v, v < 0, 10, width, pad, left);
        break;
      }
      case 'u': put_num(va_arg(ap, uint32_t), 0, 10, width, pad, left); break;
      case 'x': put_num(va_arg(ap, uint32_t), 0, 16, width, pad, left); break;
      case 's': put_str(va_arg(ap, const char*), width, left); break;
      case 'c': uart_putc((char)va_arg(ap, int)); break;
      case '%': uart_putc('%'); break;
      default: uart_putc('?'); break;
    }
  }
  va_end(ap);
}
