// The iOS app's entry point: hands the process to the Rust shell (crates/yosh-ios), whose winit
// event loop runs UIApplicationMain and never returns.
extern void yosh_ios_main(void);

int main(int argc, char *argv[])
{
    (void)argc;
    (void)argv;
    yosh_ios_main();
    return 0;
}
