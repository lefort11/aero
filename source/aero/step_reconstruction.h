#pragma once
#include "../reconstruction/mp5.h"
#include <iostream>

namespace aero {
// Меняет параметр ограничителя по фактическому CFL, в том числе после отката.
// Печатает одно сообщение на всю задачу, даже когда в ней несколько блоков.
inline double step_alpha(double previous,double current,bool implicit_time,bool report,bool show_alpha) {
    const double alpha=mp5_alpha_for_time_scheme(current,implicit_time);
    if (report && previous!=current) {
        std::cout << "CFL " << previous << " -> " << current;
        if (show_alpha) std::cout << " | MP alpha = " << alpha;
        std::cout << std::endl;
    }
    return alpha;
}

// Накладывает метки узлов на исходное ограничение ребра. stride задаёт шаг
// между строками буфера halo. Сброс не снимает ограничений геометрии сетки.
template<class Face>
inline void mark_step_face(Face& face,unsigned original,const double* marks,unsigned stride) {
    face.use_nodal_traces=original || marks[stride*face.begin] || marks[stride*face.end];
}
}
