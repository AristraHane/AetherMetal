// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// metaltests RES [-f] [NAME...]: the tests on this Mac by Apple's Metal. --gold FILE makes formats.bin. -f: do not ask the family first.
#import "gt.h"
NSData *gt_gold(void);
int main(int c, char **a) {
    gt_log_open();
    @autoreleasepool {
        if (c < 2 || !gt_start(@(a[1])))
            return 2;
        if (c == 4 && !strcmp(a[2], "--gold")) {
            @try {
                return ![gt_gold() writeToFile:@(a[3]) atomically:YES];
            } @catch (NSException *x) {
                gt_log("gold: %s", x.reason.UTF8String);
                return 1;
            }
        }
        NSMutableArray *only = [NSMutableArray new];
        for (int i = 2; i < c; i++)
            if (!strcmp(a[i], "-f"))
                gForce = YES;
            else
                [only addObject:@(a[i])];
        __block int n[3] = {0};
        __block int *np = n;
        gt_go(only.count ? only : nil,
              ^(NSString *k, GTStatus s, NSString *v) {
                np[s]++;
                gt_log("%s %s %s", k.UTF8String, gt_word(s), v.UTF8String);
              },
              ^(NSString *k){});
        gt_log("sum PASS %d FAIL %d UNSUPPORTED %d", n[0], n[1], n[2]);
        return n[1] != 0;
    }
}
