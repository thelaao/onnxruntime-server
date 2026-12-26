//
// Tests for the OpenVINO plugin execution provider integration.
//
#include <cstdlib>
#include <fstream>
#include <string>

#include "../../onnxruntime_server.hpp"
#include "../test_common.hpp"

namespace {

constexpr const char *OPENVINO_REGISTRATION_NAME = "OpenVINOExecutionProvider";
constexpr const char *OPENVINO_PLUGIN_ENV = "ONNX_SERVER_OPENVINO_PLUGIN_LIBRARY";

#ifdef _WIN32
constexpr const char *OPENVINO_PLUGIN_FILENAME = "onnxruntime_providers_openvino_plugin.dll";
#else
constexpr const char *OPENVINO_PLUGIN_FILENAME = "libonnxruntime_providers_openvino_plugin.so";
#endif

bool file_exists(const std::string &path) {
	std::ifstream file(path, std::ios::binary);
	return file.good();
}

std::string find_openvino_plugin_library() {
	if (const char *env_path = std::getenv(OPENVINO_PLUGIN_ENV); env_path != nullptr && *env_path != '\0') {
		if (file_exists(env_path))
			return env_path;
	}
	const std::string candidates[] = {
		std::string("/usr/local/onnxruntime/lib/") + OPENVINO_PLUGIN_FILENAME,
		std::string("/opt/openvino-ep/") + OPENVINO_PLUGIN_FILENAME,
		std::string("/app/openvino-ep/") + OPENVINO_PLUGIN_FILENAME,
	};
	for (const auto &candidate : candidates) {
		if (file_exists(candidate))
			return candidate;
	}
	return "";
}

#ifdef _WIN32
std::wstring to_wide(const std::string &s) {
	int size_needed = MultiByteToWideChar(CP_ACP, 0, s.c_str(), -1, NULL, 0);
	std::wstring wstr(size_needed, 0);
	MultiByteToWideChar(CP_ACP, 0, s.c_str(), -1, &wstr[0], size_needed);
	return wstr;
}
#endif

void register_probe_library(Ort::Env &env, const std::string &plugin_path) {
#ifdef _WIN32
	env.RegisterExecutionProviderLibrary(OPENVINO_REGISTRATION_NAME, to_wide(plugin_path));
#else
	env.RegisterExecutionProviderLibrary(OPENVINO_REGISTRATION_NAME, plugin_path);
#endif
}

} // namespace

TEST(unit_test_openvino, LoadsPluginAndRunsInference) {
	if (find_openvino_plugin_library().empty())
		GTEST_SKIP() << "OpenVINO EP plugin is not installed";

	Orts::onnx::session_key key("sample", "1");
	auto session = std::make_shared<Orts::onnx::session>(
		key, model1_path.string(),
		json::parse(
			R"({"openvino": {"device": "CPU"}, "session_options": {"graph_optimization_level": "disable"}})"
		)
	);

	auto j = session->to_json();
	ASSERT_TRUE(j["option"]["openvino"].is_object());
	EXPECT_EQ(j["option"]["openvino"]["device"], "CPU");
	ASSERT_TRUE(j["option"]["session_options"].contains("graph_optimization_level"));
	EXPECT_EQ(j["option"]["session_options"]["graph_optimization_level"], "disable");

	Orts::onnx::execution::context ctx(session, R"({"x": [[1]], "y": [[2]], "z": [[3]]})");
	auto result = ctx.run();
	auto output = ctx.tensors_to_json(result);
	ASSERT_TRUE(output.contains("output"));
	ASSERT_EQ(output["output"].size(), 1);
	EXPECT_GT(output["output"][0], 0);
}

// The plugin EP registry is process-wide, so concurrent sessions must share one registration
// reference and only unregister after the last session using it has been destroyed.
TEST(unit_test_openvino, RegistrationReferenceCounting) {
	auto plugin_path = find_openvino_plugin_library();
	if (plugin_path.empty())
		GTEST_SKIP() << "OpenVINO EP plugin is not installed";

	auto make_session = [&](const std::string &version) {
		Orts::onnx::session_key key("sample", version);
		return std::make_shared<Orts::onnx::session>(
			key, model1_path.string(), json::parse(R"({"openvino": true})")
		);
	};

	auto first = make_session("1");
	auto second = make_session("3");

	// While two sessions are alive the plugin name is already registered globally.
	{
		Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "openvino-probe-both");
		EXPECT_ANY_THROW(register_probe_library(env, plugin_path));
	}

	// Dropping one session must not unregister the library while the other still needs it.
	first.reset();
	{
		Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "openvino-probe-one");
		EXPECT_ANY_THROW(register_probe_library(env, plugin_path));
	}

	// Dropping the last session must release the registration so a fresh registration succeeds.
	second.reset();
	{
		Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "openvino-probe-none");
		ASSERT_NO_THROW(register_probe_library(env, plugin_path));
		EXPECT_NO_THROW(env.UnregisterExecutionProviderLibrary(OPENVINO_REGISTRATION_NAME));
	}
}

// A session constructor that fails after appending the OpenVINO EP (here in init() while applying
// an invalid input_shape) must release its registration reference rather than leaking it.
TEST(unit_test_openvino, FailedConstructionReleasesRegistration) {
	auto plugin_path = find_openvino_plugin_library();
	if (plugin_path.empty())
		GTEST_SKIP() << "OpenVINO EP plugin is not installed";

	Orts::onnx::session_key key("sample", "3");
	EXPECT_ANY_THROW(
		auto invalid_session = std::make_shared<Orts::onnx::session>(
			key, model1_path.string(),
			json::parse(R"({"openvino": true, "input_shape": {"x": [1, 2, 1]}})")
		);
	);

	// No registration reference may remain after the failed construction.
	Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "openvino-probe-failed-session");
	ASSERT_NO_THROW(register_probe_library(env, plugin_path));
	EXPECT_NO_THROW(env.UnregisterExecutionProviderLibrary(OPENVINO_REGISTRATION_NAME));
}
