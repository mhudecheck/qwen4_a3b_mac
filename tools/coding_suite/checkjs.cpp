// Run one generated JavaScript answer inside a fresh, restricted JavaScriptCore context.
#include <JavaScriptCore/JavaScript.h>
#include <sandbox.h>
#include <sys/resource.h>

#include <iostream>
#include <iterator>
#include <string>

int main() {
    const std::string source(std::istreambuf_iterator<char>(std::cin), {});
    auto context = JSGlobalContextCreate(nullptr);
    auto script = JSStringCreateWithUTF8CString(source.c_str());
    const rlimit cpu{2, 2};
    char* error = nullptr;
    if (!context || !script || setrlimit(RLIMIT_CPU, &cpu) ||
        sandbox_init("(version 1)(deny default)(allow signal (target self))", 0, &error))
        return 2;
    JSValueRef exception = nullptr;
    const auto result = JSEvaluateScript(context, script, nullptr, nullptr, 1, &exception);
    return result && !exception && JSValueIsBoolean(context, result) && JSValueToBoolean(context, result) ? 0 : 1;
}
