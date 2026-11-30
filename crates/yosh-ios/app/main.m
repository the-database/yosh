// The iOS app's entry point: hands the process to the Rust shell (crates/yosh-ios), whose winit
// event loop runs UIApplicationMain and never returns.
//
// The UIScene lifecycle: iOS 27 refuses to launch apps built with its SDK unless they adopt it
// (the app declares a scene manifest, project.yml), but winit 0.30 creates its UIWindow without a
// scene, and a window that isn't attached to a scene never shows. So every window is attached to
// the connected UIWindowScene when it's made visible, and a window made visible before the scene
// connects is attached once it does. (winit's own fix, rust-windowing/winit#4723, does the same
// inside winit; drop this once a winit release has it.)
#import <UIKit/UIKit.h>
#import <objc/runtime.h>

extern void yosh_ios_main(void);

static NSMutableArray<UIWindow *> *pending_windows;

static UIWindowScene *connected_window_scene(void)
{
    for (UIScene *s in UIApplication.sharedApplication.connectedScenes)
        if ([s isKindOfClass:UIWindowScene.class]) return (UIWindowScene *)s;
    return nil;
}

// Attach w to the connected scene, or remember it until one connects.
static void attach_to_scene(UIWindow *w)
{
    if (w.windowScene) return;
    UIWindowScene *scene = connected_window_scene();
    if (scene) {
        w.windowScene = scene;
    } else if (![pending_windows containsObject:w]) {
        [pending_windows addObject:w];
    }
}

static IMP original_make_key_and_visible;

static void yosh_make_key_and_visible(UIWindow *self, SEL cmd)
{
    attach_to_scene(self);
    ((void (*)(id, SEL))original_make_key_and_visible)(self, cmd);
}

int main(int argc, char *argv[])
{
    (void)argc;
    (void)argv;
    @autoreleasepool {
        pending_windows = [NSMutableArray array];
        Method m = class_getInstanceMethod(UIWindow.class, @selector(makeKeyAndVisible));
        original_make_key_and_visible = method_setImplementation(m, (IMP)yosh_make_key_and_visible);
        [NSNotificationCenter.defaultCenter addObserverForName:UISceneWillConnectNotification
                                                        object:nil
                                                         queue:nil
                                                    usingBlock:^(NSNotification *note) {
            if (![note.object isKindOfClass:UIWindowScene.class]) return;
            UIWindowScene *scene = (UIWindowScene *)note.object;
            for (UIWindow *w in pending_windows) {
                w.windowScene = scene;
                [w makeKeyAndVisible];
            }
            [pending_windows removeAllObjects];
        }];
    }
    yosh_ios_main();
    return 0;
}
