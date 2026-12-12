#include "whitesea/models/builtin.hpp"

#include "whitesea/model/adapter.hpp"

#include <memory>

// One WHITESEA_BUILT_MODEL(<arch>) line per model in WHITESEA_MODELS, written by cmake/models.cmake. Each model's adapter
// factory is whitesea::models::<arch>::make_adapter(), declared here so the model's headers stay out of this file.
namespace whitesea::models {
#define WHITESEA_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef WHITESEA_BUILT_MODEL

void register_builtin_models() {
    register_model_table();
#define WHITESEA_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef WHITESEA_BUILT_MODEL
}

}  // namespace whitesea::models
