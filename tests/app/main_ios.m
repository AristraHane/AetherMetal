// Copyright (c) 2026 @hane.fly
// SPDX-License-Identifier: BSD-2-Clause-Patent
// "Metal Tests": the tests of gt.m in a list. Every line also goes into the phone's log and into Documents/tests.log.
// At the start everything but the benchmarks runs. Documents/tests.txt (or the launch arguments) chooses: names or their beginnings, "force" = do not
// ask the GPU family first, "none" = wait for a finger, "bench" = the benchmarks. What is running is on the disk before it starts: when a test ends
// the program or the phone, the next start says so and goes on behind it.
#import <UIKit/UIKit.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <signal.h>
#import "gt.h"
extern int gt_copy; // gt.m: a second place for the lines
static NSString *doc(NSString *n) { return [NSHomeDirectory() stringByAppendingFormat:@"/Documents/%@", n]; }
static void keep(NSDictionary *s) { // on the disk at once, or nothing when nil
    if (!s) {
        unlink(doc(@"tests.state").fileSystemRepresentation);
        return;
    }
    NSData *d = [NSPropertyListSerialization dataWithPropertyList:s format:NSPropertyListXMLFormat_v1_0 options:0 error:NULL];
    int f = open(doc(@"tests.state").fileSystemRepresentation, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (f >= 0) {
        write(f, d.bytes, d.length);
        fcntl(f, F_FULLFSYNC);
        close(f);
    }
}
@interface T : UITableViewController
@end
@implementation T {
    NSMutableArray<NSMutableArray *> *_r;
    BOOL _running;
    NSString *_lost;
    NSCondition *_awake;
    BOOL _away;
    NSString *_variant;
}
- (void)viewDidLoad {
    [super viewDidLoad];
    self.title = @"Metal Tests";
    _awake = [NSCondition new];
    _r = [NSMutableArray new];
    for (NSString *n in gt_names())
        [_r addObject:[@[ n, @(-1), @"" ] mutableCopy]];
    self.navigationItem.rightBarButtonItem = [[UIBarButtonItem alloc] initWithTitle:@"Run again"
                                                                              style:UIBarButtonItemStylePlain
                                                                             target:self
                                                                             action:@selector(all)];
    self.navigationItem.leftBarButtonItem = [[UIBarButtonItem alloc] initWithTitle:@"Benchmarks"
                                                                             style:UIBarButtonItemStylePlain
                                                                            target:self
                                                                            action:@selector(bench)];
    NSNotificationCenter *c = NSNotificationCenter.defaultCenter;
    [c addObserver:self selector:@selector(away) name:UIApplicationDidEnterBackgroundNotification object:nil];
    [c addObserver:self selector:@selector(back) name:UIApplicationWillEnterForegroundNotification object:nil];
    NSDictionary *s = [NSDictionary dictionaryWithContentsOfFile:doc(@"tests.state")];
    gt_copy = open(doc(@"tests.log").fileSystemRepresentation, O_CREAT | O_WRONLY | (s ? O_APPEND : O_TRUNC), 0644);
    NSString *profile = NSBundle.mainBundle.infoDictionary[@"GTSubmissionVariant"];
    if ([profile isEqual:@"base"] || [profile isEqual:@"trial"])
        _variant = profile;
    gTry = _variant || [profile isEqual:@"verify"] || [NSBundle.mainBundle.bundleIdentifier hasSuffix:@"2"];
    if (!gt_start([NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:@"res"])) {
        gt_log("sum no Metal device");
        self.title = @"No Metal device";
        return;
    }
    NSString *v = NSBundle.mainBundle.infoDictionary[@"CFBundleShortVersionString"];
    keep(nil);
    if (_variant) {
        // Each launch starts a fresh set after the opening animation. Never combine a previous partial run with this one.
        self.navigationItem.leftBarButtonItem.title = @"Regression";
        self.navigationItem.leftBarButtonItem.action = @selector(all);
        self.navigationItem.rightBarButtonItem.action = @selector(submissions);
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), dispatch_get_main_queue(), ^{ [self submissions]; });
        return;
    }
    if (s && [s[@"version"] isEqual:v]) {
        NSArray *rest = s[@"rest"];
        _lost = rest.firstObject;
        gForce = [s[@"force"] boolValue];
        gt_log("%s FAIL ended the program (last run)", [rest.firstObject UTF8String]);
        [self put:rest.firstObject status:GT_FAIL text:@"the program or the device stopped here (ended the program)"];
        [self run:[rest subarrayWithRange:NSMakeRange(1, rest.count - 1)]];
        return;
    }
    NSMutableArray *a = [NSProcessInfo.processInfo.arguments mutableCopy];
    [a removeObjectAtIndex:0];
    NSString *f = [NSString stringWithContentsOfFile:doc(@"tests.txt") encoding:NSUTF8StringEncoding error:NULL];
    for (NSString *w in [f componentsSeparatedByCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet])
        if (w.length)
            [a addObject:w];
    if ([a containsObject:@"force"]) {
        gForce = YES;
        [a removeObject:@"force"];
    }
    if ([a containsObject:@"none"])
        return;
    if (a.count)
        [self run:[self named:a]];
    else
        [self all];
}
- (NSArray *)named:(NSArray *)a {
    return [gt_names() filteredArrayUsingPredicate:[NSPredicate predicateWithBlock:^BOOL(NSString *n, id b) {
                         for (NSString *o in a)
                             if ([n hasPrefix:o])
                                 return YES;
                         return NO;
                       }]];
}
- (void)all {
    [self run:[gt_names() filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"NOT SELF BEGINSWITH 'bench.'"]]];
}
- (void)bench {
    [self run:[self named:@[ @"bench" ]]];
}
- (void)submissions {
    [self run:[self named:@[ @"bench.submit." ]]];
}
- (void)away {
    [_awake lock];
    _away = YES;
    [_awake unlock];
}
- (void)back {
    [_awake lock];
    _away = NO;
    [_awake broadcast];
    [_awake unlock];
}
- (void)put:(NSString *)n status:(int)s text:(NSString *)t {
    for (NSUInteger i = 0; i < _r.count; i++)
        if ([_r[i][0] isEqual:n]) {
            _r[i][1] = @(s);
            _r[i][2] = t;
            [self.tableView reloadRowsAtIndexPaths:@[ [NSIndexPath indexPathForRow:i inSection:0] ] withRowAnimation:UITableViewRowAnimationNone];
        }
}
- (void)run:(NSArray<NSString *> *)names {
    if (_running || !names.count)
        return;
    _running = YES;
    UIApplication.sharedApplication.idleTimerDisabled = YES;
    for (NSString *n in names)
        for (NSMutableArray *r in _r)
            if ([r[0] isEqual:n]) {
                r[1] = @(-1);
                r[2] = @"";
            }
    [self.tableView reloadData];
    NSString *v = NSBundle.mainBundle.infoDictionary[@"CFBundleShortVersionString"];
    NSString *series = _variant && [names.firstObject hasPrefix:@"bench.submit."] ? _variant : nil;
    [NSThread detachNewThreadWithBlock:^{
      int k[3] = {0}, *c = k;
      NSMutableString *bad = [NSMutableString new];
      if (self->_lost) {
          k[GT_FAIL]++;
          [bad appendFormat:@" %@", self->_lost];
          self->_lost = nil;
      }
      NSMutableArray<NSString *> *reports = series ? [NSMutableArray new] : nil;
      const uint32_t run = series ? arc4random() : 0;
      for (NSUInteger i = 0; i < names.count; i++) {
          NSString *n = names[i];
          [self->_awake lock];
          while (self->_away)
              [self->_awake wait];
          [self->_awake unlock]; // (the GPU is not for programs in the background)
          keep(@{@"version" : v, @"force" : @(gForce), @"rest" : [names subarrayWithRange:NSMakeRange(i, names.count - i)]});
          dispatch_async(dispatch_get_main_queue(), ^{ self.title = F(@"%lu/%lu %@", (unsigned long)i + 1, (unsigned long)names.count, n); });
          gt_one(n, ^(NSString *m, GTStatus s, NSString *t) {
            c[s]++;
            if (s == GT_FAIL)
                [bad appendFormat:@" %@", m];
            gt_log("%s %s %s", m.UTF8String, gt_word(s), t.UTF8String);
            if (series)
                [reports addObject:F(@"submit %@ %08x %@ %s %@", series, run, m, gt_word(s), s == GT_PASS ? t : @"-")];
            dispatch_async(dispatch_get_main_queue(), ^{ [self put:m status:s text:t]; });
          });
      }
      NSString *title = F(@"%d pass, %d fail, %d n/a", k[0], k[1], k[2]);
      keep(nil);
      dispatch_async(dispatch_get_main_queue(), ^{
        self->_running = NO;
        UIApplication.sharedApplication.idleTimerDisabled = NO;
        self.title = title;
      });
      for (int i = 0; i < 3; i++) {
          // Repeat only the numeric benchmark records. The run number prevents double counting a delayed copy.
          for (NSString *report in reports)
              gt_log("%s", report.UTF8String);
          gt_log("sum PASS %d FAIL %d UNSUPPORTED %d;%s", c[0], c[1], c[2], bad.UTF8String);
          sleep(2);
      }
    }];
}
- (NSInteger)tableView:(UITableView *)t numberOfRowsInSection:(NSInteger)s {
    return _r.count;
}
- (UITableViewCell *)tableView:(UITableView *)t cellForRowAtIndexPath:(NSIndexPath *)p {
    UITableViewCell *c =
        [t dequeueReusableCellWithIdentifier:@"r"] ?: [[UITableViewCell alloc] initWithStyle:UITableViewCellStyleSubtitle reuseIdentifier:@"r"];
    NSArray *r = _r[p.row];
    int s = [r[1] intValue];
    c.textLabel.text = r[0];
    c.detailTextLabel.text = r[2];
    c.detailTextLabel.numberOfLines = 0;
    c.imageView.image = [UIImage systemImageNamed:s < 0          ? @"circle.dotted"
                                                  : s == GT_PASS ? @"checkmark.circle.fill"
                                                  : s == GT_FAIL ? @"xmark.octagon.fill"
                                                                 : @"minus.circle"];
    c.imageView.tintColor = s < 0 || s == GT_UNSUPPORTED ? UIColor.systemGrayColor : s == GT_PASS ? UIColor.systemGreenColor : UIColor.systemRedColor;
    return c;
}
- (void)tableView:(UITableView *)t didSelectRowAtIndexPath:(NSIndexPath *)p {
    [t deselectRowAtIndexPath:p animated:YES];
    [self run:@[ _r[p.row][0] ]];
}
@end
@interface S : UIResponder <UIWindowSceneDelegate>
@property(nonatomic, strong) UIWindow *window;
@end
@implementation S
- (void)scene:(UIScene *)s willConnectToSession:(UISceneSession *)e options:(UISceneConnectionOptions *)o {
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)s];
    self.window.rootViewController = [[UINavigationController alloc] initWithRootViewController:[[T alloc] initWithStyle:UITableViewStylePlain]];
    [self.window makeKeyAndVisible];
}
@end
@interface A : UIResponder <UIApplicationDelegate>
@end
@implementation A
- (UISceneConfiguration *)application:(UIApplication *)a
    configurationForConnectingSceneSession:(UISceneSession *)s
                                   options:(UISceneConnectionOptions *)o {
    UISceneConfiguration *c = [[UISceneConfiguration alloc] initWithName:nil sessionRole:s.role];
    c.delegateClass = S.class;
    return c;
}
@end
int main(int c, char **v) {
    gt_log_open();
    @autoreleasepool {
        return UIApplicationMain(c, v, nil, NSStringFromClass(A.class));
    }
}
