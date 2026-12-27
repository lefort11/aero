#ifndef AERO_RECONSTRUCTION_SCHEME_H
#define AERO_RECONSTRUCTION_SCHEME_H
#include <array>
#include <stdexcept>
#include <string>

namespace aero {
enum class ReconstructionScheme { FirstOrder, Ebr3, Ebr5, Weno3, Weno5, Mp5, MPWENO5,
                                  EbrPg3, EbrPg5 };
// Способ продолжения геометрического шаблона за конец ребра.
enum class StencilGeometry { Straight, Ijk, Pl, Auto };
enum class ReconstructionFamily { Constant, Ebr, Weno, Mp };

// Моменты медианных ячеек требуют самостоятельного пространственного оператора.
inline bool is_sparse_pg(ReconstructionScheme scheme) {
    return scheme==ReconstructionScheme::EbrPg3 || scheme==ReconstructionScheme::EbrPg5;
}

// Настройки, построение шаблона и разбиение MPI читают одно описание схемы.
struct ReconstructionSchemeInfo {
    ReconstructionScheme scheme;  // Значение в программном интерфейсе.
    const char* name;             // Значение reconstruction в main.txt.
    ReconstructionFamily family;  // Способ поиска опорных точек и применения весов.
    unsigned layers;              // Сколько слоёв соседей потребуется при полной реконструкции.
    double default_memory_factor; // Начальная оценка памяти при разбиении MPI, до переопределения в main.txt.
};

// MP5 и WENO используют одни и те же строки направленных наклонов.
inline bool uses_slope_rows(ReconstructionFamily family) {
    return family == ReconstructionFamily::Weno || family == ReconstructionFamily::Mp;
}

namespace detail {
// Единственный список имён и требований к геометрии.
#ifdef AERO_HAS_PETROVGALERKIN
using SchemeTable = std::array<ReconstructionSchemeInfo, 9>;
#else
using SchemeTable = std::array<ReconstructionSchemeInfo, 7>;
#endif
// Возвращает общую для всех вызовов таблицу имён, доступных в этой сборке.
inline const SchemeTable& reconstruction_schemes() {
    static const SchemeTable schemes = {{
         {ReconstructionScheme::FirstOrder, "first_order", ReconstructionFamily::Constant, 0, 4},
         {ReconstructionScheme::Ebr3, "ebr3", ReconstructionFamily::Ebr, 1, 12},
         {ReconstructionScheme::Ebr5, "ebr5", ReconstructionFamily::Ebr, 2, 16},
         {ReconstructionScheme::Weno3, "weno3", ReconstructionFamily::Weno, 1, 16},
         {ReconstructionScheme::Weno5, "weno5", ReconstructionFamily::Weno, 2, 24},
         {ReconstructionScheme::Mp5, "mp5", ReconstructionFamily::Mp, 2, 24},
         {ReconstructionScheme::MPWENO5, "MPWENO5", ReconstructionFamily::Mp, 2, 24},
#ifdef AERO_HAS_PETROVGALERKIN
         // Адреса после объединения моментов лежат в пределах двух рёбер.
         {ReconstructionScheme::EbrPg3, "ebrpg3", ReconstructionFamily::Ebr, 2, 12},
         {ReconstructionScheme::EbrPg5, "ebrpg5", ReconstructionFamily::Ebr, 2, 16},
#endif
    }};
    return schemes;
}
}

// Преобразует имя в описание схемы. При ошибке сохраняет место в файле настроек.
inline ReconstructionSchemeInfo reconstruction_scheme(const std::string& name,
                                                      const std::string& where = "reconstruction") {
    for (const auto& info : detail::reconstruction_schemes()) {
        if (name == info.name || (name == "mpweno5" && info.scheme == ReconstructionScheme::MPWENO5) ||
            (name == "MP5" && info.scheme == ReconstructionScheme::Mp5)) {
            return info;
        }
    }
    throw std::invalid_argument(where + ": unknown value " + name);
}

// Ошибка параметров или построения шаблона реконструкции.
class ReconstructionError : public std::runtime_error {
public:
    // Создаёт исключение с переданным диагностическим сообщением.
    explicit ReconstructionError(const std::string& message) : std::runtime_error(message) {}
};

// Программные вызовы и чтение настроек поддерживают один набор схем.
inline ReconstructionSchemeInfo reconstruction_scheme(ReconstructionScheme scheme) {
    for (const auto& info : detail::reconstruction_schemes()) {
        if (info.scheme == scheme) {
            return info;
        }
    }
    throw ReconstructionError("Invalid reconstruction scheme");
}

// Возвращает имя геометрии для журнала и ключа восстановления расчёта.
inline const char* stencil_geometry_name(StencilGeometry geometry) {
    switch (geometry) {
    case StencilGeometry::Straight: return "straight";
    case StencilGeometry::Ijk: return "ijk";
    case StencilGeometry::Pl: return "pl";
    case StencilGeometry::Auto: return "auto";
    }
    throw ReconstructionError("Invalid stencil geometry");
}

// Разбирает имя в нижнем регистре. При ошибке указывает место where в файле настроек.
inline StencilGeometry stencil_geometry(const std::string& name, const std::string& where) {
    for (auto geometry : {StencilGeometry::Straight, StencilGeometry::Ijk, StencilGeometry::Pl, StencilGeometry::Auto})
        if (name == stencil_geometry_name(geometry)) return geometry;
    throw std::invalid_argument(where + ": unknown value " + name);
}

// Параметры реконструкции, общие для всех блоков и разделов одной постановки.
struct ReconstructionSettings {
    ReconstructionScheme scheme = ReconstructionScheme::Ebr3; // Запрошенная схема на обеих сторонах ребра.
    StencilGeometry geometry = StencilGeometry::Straight; // Способ выбора опорных точек.
    double max_turn_degrees = 36.; // Предельное отклонение от продолжения ребра в градусах.
    double mp5_alpha = 4.; // Безразмерный параметр ограничителя MP при начальном CFL.
    bool mpweno_ad_corr = true; // Добавлять chi_boost к весам MPWENO5.

    // Возвращает каноническое имя схемы для вывода и восстановления расчёта.
    const char* name() const { return reconstruction_scheme(scheme).name; }
};
}
#endif
