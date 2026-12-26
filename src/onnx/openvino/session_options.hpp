//
// OpenVINO execution provider options (ONNX Runtime plugin EP).
//

#ifndef ONNXRUNTIME_SERVER_OPENVINO_SESSION_OPTIONS_HPP
#define ONNXRUNTIME_SERVER_OPENVINO_SESSION_OPTIONS_HPP

#include "../../onnxruntime_server.hpp"

// Register the OpenVINO plugin EP library with env, select the requested Intel device
// (CPU by default), append it to session_options, and return the normalized option echo.
// registered is set to true when the plugin library was registered with env; the session
// destructor is responsible for unregistering it.
json append_openvino_session_options(
	Ort::Env &env, Ort::SessionOptions &session_options, const json &option, bool &registered
);

// Unregister a previously registered OpenVINO plugin EP library. Safe to call on failure.
void unregister_openvino_session_options(Ort::Env &env, bool &registered);

#endif // ONNXRUNTIME_SERVER_OPENVINO_SESSION_OPTIONS_HPP
