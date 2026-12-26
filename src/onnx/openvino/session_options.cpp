//
// OpenVINO execution provider options (ONNX Runtime plugin EP).
//

#include "session_options.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <dlfcn.h>
#endif

namespace {

constexpr const char *OPENVINO_EP_NAME = "OpenVINOExecutionProvider";
constexpr const char *OPENVINO_AUTO_EP_NAME = "OpenVINOExecutionProvider.AUTO";
constexpr const char *OPENVINO_REGISTRATION_NAME = "OpenVINOExecutionProvider";
constexpr const char *OPENVINO_PLUGIN_ENV = "ONNX_SERVER_OPENVINO_PLUGIN_LIBRARY";
#ifdef _WIN32
constexpr const char *OPENVINO_PLUGIN_FILENAME = "onnxruntime_providers_openvino_plugin.dll";
#else
constexpr const char *OPENVINO_PLUGIN_FILENAME = "libonnxruntime_providers_openvino_plugin.so";
#endif

std::string to_upper(std::string value) {
	std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
		return static_cast<char>(std::toupper(c));
	});
	return value;
}

std::string value_to_string(const json &v) {
	if (v.is_string())
		return v.get<std::string>();
	if (v.is_boolean())
		return v.get<bool>() ? "true" : "false";
	if (v.is_number_integer())
		return std::to_string(v.get<int64_t>());
	if (v.is_number_unsigned())
		return std::to_string(v.get<uint64_t>());
	if (v.is_number_float())
		return v.dump();
	return v.dump();
}

bool file_exists(const std::string &path) {
	std::ifstream file(path, std::ios::binary);
	return file.good();
}

std::string library_directory_from_process() {
#ifndef _WIN32
	Dl_info info{};
	auto version_fn = Ort::GetApi().GetAvailableProviders;
	if (version_fn != nullptr && dladdr(reinterpret_cast<void *>(version_fn), &info) != 0 &&
		info.dli_fname != nullptr) {
		std::string path(info.dli_fname);
		auto slash = path.find_last_of('/');
		if (slash != std::string::npos)
			return path.substr(0, slash);
	}
#endif
	return "";
}

std::string resolve_plugin_library(const json &openvino) {
	if (openvino.is_object() && openvino.contains("plugin_library") && openvino["plugin_library"].is_string()) {
		auto path = openvino["plugin_library"].get<std::string>();
		if (!path.empty() && file_exists(path))
			return path;
		throw onnxruntime_server::runtime_error(
			"OpenVINO EP plugin library not found at plugin_library: " + path
		);
	}

	const char *env_path = std::getenv(OPENVINO_PLUGIN_ENV);
	if (env_path != nullptr && *env_path != '\0') {
		std::string path(env_path);
		if (file_exists(path))
			return path;
		throw onnxruntime_server::runtime_error(
			std::string("OpenVINO EP plugin library not found at ") + OPENVINO_PLUGIN_ENV + ": " + path
		);
	}

	auto process_dir = library_directory_from_process();
	if (!process_dir.empty()) {
		auto candidate = process_dir + "/" + OPENVINO_PLUGIN_FILENAME;
		if (file_exists(candidate))
			return candidate;
	}

	std::vector<std::string> candidates = {
		std::string("/app/openvino-ep/") + OPENVINO_PLUGIN_FILENAME,
		std::string("/usr/local/onnxruntime/lib/") + OPENVINO_PLUGIN_FILENAME,
		std::string("/opt/openvino-ep/") + OPENVINO_PLUGIN_FILENAME,
	};
	for (const auto &candidate : candidates) {
		if (file_exists(candidate))
			return candidate;
	}

	throw onnxruntime_server::runtime_error(
		std::string("OpenVINO EP plugin library (") + OPENVINO_PLUGIN_FILENAME +
		") was not found. Install the OpenVINO EP plugin or set " + OPENVINO_PLUGIN_ENV + "."
	);
}

#ifdef _WIN32
std::wstring to_wide(const std::string &s) {
	int size_needed = MultiByteToWideChar(CP_ACP, 0, s.c_str(), -1, NULL, 0);
	std::wstring wstr(size_needed, 0);
	MultiByteToWideChar(CP_ACP, 0, s.c_str(), -1, &wstr[0], size_needed);
	return wstr;
}
#endif

// ONNX Runtime's plugin EP registry is process-wide, even though RegisterExecutionProviderLibrary
// takes an Ort::Env*. Sessions each own their own Env, so register once and reference-count
// sessions until the last OpenVINO session releases the plugin.
std::mutex registration_mutex;
int registration_count = 0;
std::string registered_library_path;

void acquire_plugin_library(Ort::Env &env, const std::string &library_path, bool &registered) {
	std::lock_guard<std::mutex> lock(registration_mutex);
	if (registration_count == 0) {
		try {
#ifdef _WIN32
			env.RegisterExecutionProviderLibrary(OPENVINO_REGISTRATION_NAME, to_wide(library_path));
#else
			env.RegisterExecutionProviderLibrary(OPENVINO_REGISTRATION_NAME, library_path);
#endif
		} catch (const Ort::Exception &e) {
			throw onnxruntime_server::runtime_error(
				std::string("Failed to load OpenVINO EP plugin library (") + library_path + "): " + e.what()
			);
		}
		registered_library_path = library_path;
	} else if (registered_library_path != library_path) {
		throw onnxruntime_server::runtime_error(
			"OpenVINO EP plugin library is already registered from a different path: " + registered_library_path
		);
	}
	++registration_count;
	registered = true;
}

void parse_openvino_option(
	const json &openvino, std::string &device, std::unordered_map<std::string, std::string> &ep_options
) {
	device = "CPU";
	if (!openvino.is_object())
		return;

	auto set_device = [&](const json &value) {
		if (value.is_string()) {
			auto requested = value.get<std::string>();
			if (!requested.empty())
				device = to_upper(requested);
		}
	};

	if (openvino.contains("device"))
		set_device(openvino["device"]);
	else if (openvino.contains("device_type"))
		set_device(openvino["device_type"]);

	auto add_option = [&](const std::string &key, const json &value) {
		if (key.empty())
			return;
		ep_options[key] = value_to_string(value);
	};

	for (auto it = openvino.begin(); it != openvino.end(); ++it) {
		const auto &key = it.key();
		if (key == "device" || key == "device_type" || key == "plugin_library")
			continue;
		if (key == "options" && it.value().is_object()) {
			for (auto nested = it.value().begin(); nested != it.value().end(); ++nested)
				add_option(nested.key(), nested.value());
			continue;
		}
		add_option(key, it.value());
	}
}

std::vector<Ort::ConstEpDevice> select_devices(Ort::Env &env, const std::string &device) {
	const bool auto_device = device == "AUTO";
	const std::string ep_name = auto_device ? OPENVINO_AUTO_EP_NAME : OPENVINO_EP_NAME;

	std::vector<Ort::ConstEpDevice> selected;
	std::vector<std::string> available;

	for (const auto &ep_device : env.GetEpDevices()) {
		const char *name = ep_device.EpName();
		if (name == nullptr || ep_name != name)
			continue;

		const char *ov_device = ep_device.EpMetadata().GetValue("ov_device");
		std::string ov_device_name = to_upper(ov_device != nullptr ? ov_device : "");
		if (!ov_device_name.empty())
			available.push_back(ov_device_name);

		if (auto_device) {
			selected.push_back(ep_device);
			continue;
		}

		const bool exact_match = ov_device_name == device;
		const bool gpu_family_match = device == "GPU" && ov_device_name.rfind("GPU.", 0) == 0;
		if (exact_match || gpu_family_match) {
			selected.push_back(ep_device);
			break;
		}
	}

	if (selected.empty()) {
		std::ostringstream message;
		message << "OpenVINO device not found: " << device;
		if (!available.empty()) {
			message << " (available:";
			for (const auto &name : available)
				message << " " << name;
			message << ")";
		}
		throw onnxruntime_server::runtime_error(message.str());
	}
	return selected;
}

} // namespace

void unregister_openvino_session_options(Ort::Env &env, bool &registered) {
	if (!registered)
		return;
	registered = false;

	std::lock_guard<std::mutex> lock(registration_mutex);
	if (registration_count <= 0 || --registration_count > 0)
		return;
	registered_library_path.clear();
	try {
		env.UnregisterExecutionProviderLibrary(OPENVINO_REGISTRATION_NAME);
	} catch (const std::exception &e) {
		PLOG(L_WARNING) << "Failed to unregister OpenVINO EP plugin: " << e.what() << std::endl;
	}
}

json append_openvino_session_options(
	Ort::Env &env, Ort::SessionOptions &session_options, const json &option, bool &registered
) {
	const auto &openvino = option["openvino"];
	auto library_path = resolve_plugin_library(openvino);

	std::string device;
	std::unordered_map<std::string, std::string> ep_options;
	parse_openvino_option(openvino, device, ep_options);

	try {
		acquire_plugin_library(env, library_path, registered);
		auto selected_devices = select_devices(env, device);

		try {
			session_options.AppendExecutionProvider_V2(env, selected_devices, ep_options);
		} catch (const Ort::Exception &e) {
			throw onnxruntime_server::runtime_error(std::string("Failed to append OpenVINO EP: ") + e.what());
		}

		json result = json::object();
		result["device"] = device;
		for (const auto &entry : ep_options)
			result[entry.first] = entry.second;
		return result;
	} catch (...) {
		unregister_openvino_session_options(env, registered);
		throw;
	}
}
