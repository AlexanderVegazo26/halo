# HALO Vulkan/RADV backend (TRD §3.2, §20, §41).
#
# Shaders under shaders/ are compiled to SPIR-V by glslc at build time, validated with
# spirv-val when available, and embedded into the library together with the SHA-256 of
# each SPIR-V blob (for pipeline-cache validation). A missing glslc fails configure.

find_package(Vulkan REQUIRED)

find_program(HALO_GLSLC glslc)
if(NOT HALO_GLSLC)
  message(FATAL_ERROR "HALO_BUILD_VULKAN=ON requires glslc (shaderc) to compile compute "
                      "shaders (TRD §41). Install shaderc/glslc or configure with "
                      "-DHALO_BUILD_VULKAN=OFF.")
endif()
find_program(HALO_SPIRV_VAL spirv-val)
if(NOT HALO_SPIRV_VAL)
  message(WARNING "spirv-val not found: embedded SPIR-V will not be validated at build time")
endif()

set(HALO_VK_TARGET_ENV vulkan1.3)

# name  ->  shaders/<path>.comp   (name must be unique; it is the lookup key at runtime)
# A variant entry `<name>=<path>:<DEFINE>[=<value>][,...]` compiles shaders/<path>.comp again with
# those -D defines (one source, no hand-kept copy); its registry name is <name>'s file name.
set(HALO_VK_SHADERS
  norm/rms_norm
  matmul/matvec_f32
  matmul/matvec_q8_0
  matmul/matvec_f32_gates=matmul/matvec_f32:HALO_GDN_GATES  # GDN gates epilogue on the fused beta|alpha gemv (HALO_FUSE_GEMV=ba)
  matmul/matvec_q8_0_gates=matmul/matvec_q8_0:HALO_GDN_GATES
  matmul/matvec_f32_swiglu=matmul/matvec_f32:HALO_SWIGLU  # SwiGLU epilogue on the fused gate|up gemv (HALO_FUSE_GEMV=ffn, tree reduction)
  matmul/matvec_q8_0_swiglu=matmul/matvec_q8_0:HALO_SWIGLU
  matmul/matvec_q4_k_swiglu=matmul/matvec_q4_k:HALO_SWIGLU
  matmul/matvec_q5_k_swiglu=matmul/matvec_q5_k:HALO_SWIGLU
  matmul/matvec_q6_k_swiglu=matmul/matvec_q6_k:HALO_SWIGLU
  matmul/matvec_iq4_xs_swiglu=matmul/matvec_iq4_xs:HALO_SWIGLU
  matmul/matvec_iq4_nl_swiglu=matmul/matvec_iq4_nl:HALO_SWIGLU
  matmul/matvec_q3_k_swiglu=matmul/matvec_q3_k:HALO_SWIGLU
  matmul/matvec_iq3_s_swiglu=matmul/matvec_iq3_s:HALO_SWIGLU
  matmul/matvec_q4_k
  matmul/matvec_q5_k
  matmul/matvec_q6_k
  matmul/matvec_iq4_xs
  matmul/matvec_q5_k_rp  # planar-repacked weights (opt-in HALO_REPACK=1; gemv variant kGemvRepacked)
  matmul/matvec_q6_k_rp
  matmul/matvec_iq4_xs_rp
  matmul/matvec_q4_k_sg=matmul/matvec_q4_k:HALO_SUBGROUP_REDUCE  # subgroupAdd-reduction variants (opt-in HALO_SUBGROUP_REDUCE=1; every chunk, n_vec 1..8)
  matmul/matvec_q5_k_sg=matmul/matvec_q5_k:HALO_SUBGROUP_REDUCE
  matmul/matvec_q6_k_sg=matmul/matvec_q6_k:HALO_SUBGROUP_REDUCE
  matmul/matvec_iq4_xs_sg=matmul/matvec_iq4_xs:HALO_SUBGROUP_REDUCE
  matmul/matvec_iq4_nl_sg=matmul/matvec_iq4_nl:HALO_SUBGROUP_REDUCE
  matmul/matvec_q3_k_sg=matmul/matvec_q3_k:HALO_SUBGROUP_REDUCE
  matmul/matvec_iq3_s_sg=matmul/matvec_iq3_s:HALO_SUBGROUP_REDUCE
  matmul/matvec_q4_k_normed=matmul/matvec_q4_k:HALO_FUSE_NORM  # rms_norm fused into the matvec prologue, any n_vec (opt-in HALO_FUSE_NORM=1)
  matmul/matvec_q5_k_normed=matmul/matvec_q5_k:HALO_FUSE_NORM
  matmul/matvec_q6_k_normed=matmul/matvec_q6_k:HALO_FUSE_NORM
  matmul/matvec_iq4_xs_normed=matmul/matvec_iq4_xs:HALO_FUSE_NORM
  matmul/matvec_f32_normed=matmul/matvec_f32:HALO_FUSE_NORM  # shared matvec_quant_main.glsl body, decode + batched forms
  matmul/matvec_q8_0_normed=matmul/matvec_q8_0:HALO_FUSE_NORM
  matmul/matvec_iq4_nl
  matmul/matvec_q3_k
  matmul/matvec_iq3_s
  matmul/matmul_cm_q4_k  # cooperative-matrix prefill GEMMs (opt-in HALO_COOPMAT=1)
  matmul/matmul_cm_q5_k
  matmul/matmul_cm_q6_k
  matmul/matmul_cm_iq4_xs
  matmul/matmul_cm_iq4_nl
  matmul/matmul_cm_q3_k
  matmul/matmul_cm_iq3_s
  linear_attn/gated_delta_rule_decode
  linear_attn/gated_delta_rule_decode_reg  # register-resident state variant (default for d_k <= 128; HALO_GDN_REG=0 opts out)
  linear_attn/gated_delta_rule_chunked
  linear_attn/gdn_gcheck
  linear_attn/conv1d_silu
  norm/gated_rms_norm
  norm/add_rms_norm
  eltwise/eltwise
  eltwise/gdn_gates
  rope/rope_neox
  get_rows/get_rows_f32
  get_rows/get_rows_q8_0
  get_rows/get_rows_q4_k
  get_rows/get_rows_q5_k
  get_rows/get_rows_q6_k
  get_rows/get_rows_iq4_xs
  get_rows/get_rows_iq4_nl
  get_rows/get_rows_q3_k
  get_rows/get_rows_iq3_s
  sample/topk
  matmul/matvec_q4_k_experts=matmul/matvec_q4_k:HALO_EXPERTS  # Qwen4 experts: rows picked by moe_route (D-018)
  matmul/matvec_q5_k_experts=matmul/matvec_q5_k:HALO_EXPERTS
  matmul/matvec_q6_k_experts=matmul/matvec_q6_k:HALO_EXPERTS
  norm/grouped_rms_norm=norm/rms_norm:HALO_GROUPED
  qwen4/moe_route
  qwen4/moe_combine
  qwen4/hc_mix
  qwen4/hc_combine
  attention/kv_write
  attention/attention
  attention/kv_write_f16
  attention/kv_write_q8
  attention/attention_f16
  attention/attention_q8
  attention/attention_tree  # tree-masked fp32 attention (opt-in HALO_MTP_TREE=1)
  reduce/argmax_partial
  reduce/argmax_final
  reduce/argmax_ids  # dense int32 winning ids of the argmax results (LmHeadArgs::ids, HALO_MTP_CHAIN)
  argmax_ids_scatter=reduce/argmax_ids:HALO_IDS_SCATTER  # + a copy of each id at its slot (LmHeadArgs::ids_scatter)
  argmax_ids_map=reduce/argmax_ids:HALO_IDS_MAP  # ids through a row -> token id map (LmHeadArgs::id_map, gathered draft head)
  argmax_ids_scatter_map=reduce/argmax_ids:HALO_IDS_SCATTER,HALO_IDS_MAP  # scatter + map
)

set(_shader_dir ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
set(_gen_dir ${CMAKE_CURRENT_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${_gen_dir} ${CMAKE_CURRENT_BINARY_DIR}/spirv)

set(_gen_sources)
set(_decls "")
set(_entries "")
foreach(_entry IN LISTS HALO_VK_SHADERS)
  set(rel ${_entry})
  set(_defs)
  set(_deps)
  if(_entry MATCHES "^([^=:]+)=([^=:]+):([A-Za-z_][A-Za-z0-9_]*(=[^,=:]*)?(,[A-Za-z_][A-Za-z0-9_]*(=[^,=:]*)?)*)$")
    set(_variant ${CMAKE_MATCH_1})
    set(rel ${CMAKE_MATCH_2})
    string(REPLACE "," ";" _dlist "${CMAKE_MATCH_3}")
    foreach(_d IN LISTS _dlist)
      list(APPEND _defs -D${_d})
    endforeach()
    get_filename_component(_name ${_variant} NAME)
    # The define list lives in this file, so a variant rebuilds when it changes (Makefile
    # generators don't track command lines).
    set(_deps ${CMAKE_CURRENT_LIST_FILE})
  elseif(_entry MATCHES "[=:]")
    message(FATAL_ERROR "HALO_VK_SHADERS entry '${_entry}': expected <name>=<path>:<DEFINE>[=<value>][,...] "
                        "(values without ',', '=' or ':')")
  else()
    get_filename_component(_name ${rel} NAME)
  endif()
  list(JOIN _defs " " _defs_shown)
  if(_defs_shown)
    string(PREPEND _defs_shown " ")
  endif()
  set(_src ${_shader_dir}/${rel}.comp)
  set(_spv ${CMAKE_CURRENT_BINARY_DIR}/spirv/${_name}.spv)
  set(_cpp ${_gen_dir}/spv_${_name}.cpp)
  set(_id k_shader_${_name})

  set(_val_cmd)
  if(HALO_SPIRV_VAL)
    set(_val_cmd COMMAND ${HALO_SPIRV_VAL} --target-env ${HALO_VK_TARGET_ENV} ${_spv})
  endif()
  # No -g: debug info would embed source paths and break reproducibility.
  add_custom_command(
    OUTPUT ${_spv}
    COMMAND ${HALO_GLSLC} --target-env=${HALO_VK_TARGET_ENV} -O -Werror
            -I ${_shader_dir}/common ${_defs} -MD -MF ${_spv}.d -o ${_spv} ${_src}
    ${_val_cmd}
    DEPENDS ${_src} ${_deps}
    DEPFILE ${_spv}.d
    COMMENT "glslc ${rel}.comp${_defs_shown}"
    VERBATIM)
  add_custom_command(
    OUTPUT ${_cpp}
    COMMAND ${CMAKE_COMMAND} -DSPV=${_spv} -DID=${_id} -DNAME=${_name}
            -DSOURCE=${rel}.comp -DOUT=${_cpp}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake
    DEPENDS ${_spv} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake
    COMMENT "embed ${_name}.spv"
    VERBATIM)
  list(APPEND _gen_sources ${_cpp})
  string(APPEND _decls "extern constinit const EmbeddedShader ${_id};\n")
  string(APPEND _entries "    &${_id},\n")
endforeach()

# The registry table is known at configure time (names only; bytes and hashes come from
# the per-shader generated sources above).
file(CONFIGURE OUTPUT ${_gen_dir}/shader_table.cpp CONTENT
"// GENERATED by backends/vulkan/CMakeLists.txt — do not edit.
#include \"shader_registry.h\"

namespace halo::vulkan::detail {
${_decls}
constinit const EmbeddedShader* const k_shader_table[] = {
${_entries}};
constinit const std::span<const EmbeddedShader* const> k_shaders{k_shader_table};
}  // namespace halo::vulkan::detail
" @ONLY)

add_library(halo_backend_vulkan STATIC
  src/context.cpp
  src/device_info.cpp
  src/buffer.cpp
  src/kernel.cpp
  src/stream.cpp
  src/ops.cpp
  src/ops_layer.cpp
  src/ops_paged.cpp
  src/ops_head.cpp
  src/ops_qwen4.cpp
  src/shaders.cpp
  src/sha256.cpp
  src/vk_util.cpp
  ${_gen_sources}
  ${_gen_dir}/shader_table.cpp)
target_include_directories(halo_backend_vulkan
  PUBLIC ${PROJECT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
# halo_tensor is PUBLIC: the public ops.h uses halo::DType (halo/tensor/dtype.h), code
# review N-2.
if(NOT TARGET halo_tensor)
  message(FATAL_ERROR "backends/vulkan needs halo_tensor: add 'tensor' to HALO_ONLY")
endif()
target_link_libraries(halo_backend_vulkan PUBLIC halo_core halo_tensor Vulkan::Vulkan PRIVATE halo_warnings)
