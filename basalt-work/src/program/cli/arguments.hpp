#pragma once

#include <optional>
#include <string>

namespace whitesea::program { struct CommonOptions; }
namespace whitesea::model { class ModelAdapter; }

namespace whitesea::program::cli {

// An exit code for help or an invalid argument; otherwise startup can continue.
std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter);

}  // namespace whitesea::program::cli
