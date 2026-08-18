/*
 * Copyright 2026 Infinibay
 * SPDX-License-Identifier: MIT
 *
 * Executable wrapper for the implementation-level descriptor-copy self-test compiled from
 * infinigpu_descriptor.c with INFINIGPU_DESCRIPTOR_COPY_TEST.
 */

#include <stdio.h>

int infinigpu_descriptor_copy_self_test(void);

int
main(void)
{
   const int line = infinigpu_descriptor_copy_self_test();
   if (line != 0) {
      fprintf(stderr, "infinigpu descriptor-copy self-test failed at source line %d\n", line);
      return 1;
   }
   puts("infinigpu descriptor-copy self-test: OK");
   return 0;
}
