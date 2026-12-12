#pragma once

#include "whitesea/model/adapter.hpp"
#include "whitesea/program/options.hpp"

namespace whitesea::program::generate {

/// A model served through its sessions, to its exit code.
int run_session_model(whitesea::program::CommonOptions& o, const whitesea::model::ModelAdapter& adapter);

}  // namespace whitesea::program::generate
