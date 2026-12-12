// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "whitesea/model/adapter.hpp"

namespace whitesea::program::serve {

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions& o, whitesea::core::ModelFile& file, const whitesea::model::ModelAdapter& adapter,
                whitesea::model::Started& started);

}  // namespace whitesea::program::serve
