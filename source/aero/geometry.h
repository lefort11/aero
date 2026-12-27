#ifndef AERO_GEOMETRY_H
#define AERO_GEOMETRY_H
#include "../mesh/partition.h"
#include <fstream>
namespace aero {
struct CvView;
struct RunSettings;
class Processes;
// Открывает таблицу path с точностью обратимого чтения double.
// Возвращает поток с классической локалью и исключениями при ошибках записи.
std::ofstream geometry_table(const std::string& path);
// Строит контрольные объёмы и записывает геометрию каждого процесса.
void export_case_geometry(const RunSettings& run, const Processes& world, bool archive);
// Записывает объёмы и площади с исходными номерами узлов и граней.
// Ненулевая запись в sliding исключает участок из физических границ B.
void write_geometry(const std::string& output, const Mesh& mesh, const CvView& cv,
                    const MeshPartition* partition, int rank, int ranks, const unsigned* sliding = nullptr);
}
#endif
