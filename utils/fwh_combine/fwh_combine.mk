# Построчная обработка таблиц работает на хосте. Для публикации используется общий объект ввода-вывода.
COMBINE_DIR := utils/fwh_combine
COMBINE_SOURCES := $(addprefix $(COMBINE_DIR)/,main.cpp config.cpp table_reader.cpp combine.cpp)
COMBINE_HEADERS := $(wildcard $(COMBINE_DIR)/*.h) utils/fwh/config_text.h utils/fwh/table_writer.h source/io/output_paths.h source/io/cli_help.h source/io/settings_text.h $(OUTPUT_HEADERS)
$(BUILD)/fwh_combine$(EXE): $(COMBINE_SOURCES) $(COMBINE_HEADERS) $(BUILD)/io_staged_field_file.o | $(BUILD)
	$(call action,Compiling and linking,$@)
	$(CXX) $(CPPFLAGS) $(filter-out -std=%,$(CXXFLAGS)) -std=c++17 $(COMBINE_SOURCES) $(BUILD)/io_staged_field_file.o $(LDFLAGS) -o "$@"

.PHONY: fwh_combine fwh_combine-test
fwh_combine: $(BIN)/fwh_combine$(EXE)
programs all: fwh_combine
fwh_combine-test: fwh_combine
	$(running_test)
	"$(PYTHON)" qa/fwh_combine.py --combine "$(BIN)/fwh_combine$(EXE)"
test: fwh_combine-test
