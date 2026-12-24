idf_component_register(
    SRCS
        "src/lite_mcu.c"
        "src/lite_mcu_tok.c"
    INCLUDE_DIRS
        "include"
)

target_compile_options(${COMPONENT_LIB} PRIVATE
    -std=c11
    -Wall
    -Wextra
    -Werror
)
