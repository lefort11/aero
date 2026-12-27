Конвертер Gmsh / CGNS / another -> AEROMESH v3
===================================

Утилита работает на CPU, использует C++11 и не требует CUDA.
CGNS/HDF5 подключаются только к конвертеру, не к классу сетки.

Для текстовых идентификаторов Gmsh и another функция `detail::decimal_id` проверяет переполнение до умножения на десять. Ограничения на длину записи и сообщения об ошибках задаёт соответствующий формат.

Запуск из корня проекта:
```text
build/cmake/machine/bin/mesh_converter.exe utils/converter/examples/line.msh build/line.mesh --format text
build/cmake/machine/bin/mesh_converter.exe input.msh output.mesh
build/cmake/machine/bin/mesh_converter.exe input.cgns output.mesh --format binary
build/cmake/machine/bin/mesh_converter.exe input.msh output.mesh --format lzma
build/cmake/machine/bin/mesh_converter.exe input.cgns output.mesh --base 1 --zone 2
build/cmake/machine/bin/mesh_converter.exe path/to/me1_ntte output.mesh
build/cmake/machine/bin/mesh_converter.exe path/to/me1_ntte/mesh.txt output.mesh --format text
build/cmake/machine/bin/mesh_converter.exe path/to/MESH output-bin.mesh --from another --format binary
build/cmake/machine/bin/mesh_converter.exe --help
```

Первые два аргумента обязательны: INPUT (входная сетка), OUTPUT (выходной путь).
Без аргументов или при отсутствии одного из них печатается краткая справка
в stderr, код возврата 1. По --help или -h справка идёт в stdout, код 0.

Формат входа определяется по .msh/.cgns, каталогу с mesh.txt или пути mesh.txt;
либо задаётся через --from gmsh|cgns|another.
Выход: text, binary или lzma (сжатая бинарная сетка v3), по умолчанию binary.
LZMA подключена через общую библиотеку aero_io; описание: source/io/README.md.
Существующий выходной файл не перезаписывается. Вход полностью читается и
проверяется до открытия выходного файла. Ошибка возвращает код 1.
Ошибка записи может оставить неполный выходной файл.

Границы и масштаб:
- Gmsh: имена физических групп размерности cell_dimension - 1.
  Если имя группы отсутствует, используется physical_<номер>.
- CGNS: имена узлов BC_t; типы граничных условий не переносятся.
```text
Для Vertex список узлов отмечает все внешние грани, целиком лежащие
в этом списке. Пересекающиеся назначения разных имён отклоняются.
```
- Внешние грани без меток получают имя unmarked. Меняется через
```text
--unmarked NAME. В библиотечном API пустой Options::unmarked_name
запрещает немаркированные внешние грани.
```
- В файл записываются координаты узлов исходной сетки.
- Одна грань хранится один раз, её ориентация задаётся относительно элемента.
```text
Вход должен иметь согласованную ориентацию элементов. Конвертер не
исправляет инвертированные/вырожденные элементы и не проверяет пересечения.
```
- Метки объёмных областей и данные решения в формат сетки не переносятся.

Поддерживаемые входы:
another:
```text
Обычная 2D/3D сетка: mesh.txt, coordinate.msh, topo.msh, bctopo.msh,
label.txt. В mesh.txt указывается MeshFormat text или MeshFormat 0.
Координаты и обе таблицы связности читаются из текстовых .msh. Кодировка имён — UTF-8.
Идентификаторы узлов начинаются с нуля. Координаты записаны по узлам:
x y или x y z. NumCoords задаёт размерность.
Размеры: Num_Node / Num_Elem / Num_BndFace либо Nn / Nt / NFaceBC.
При NumCoords=3, Nt=0 и NFaceBC>0 конвертер читает поверхностную сетку
из mesh.txt, coordinate.msh и bctopo.msh. Каждая грань становится двумерной
ячейкой с исходным обходом вершин. Сохраняются все три координаты узлов.
ID метки грани считывается и пропускается. Открытые рёбра получают имя
из --unmarked (по умолчанию unmarked).
MeshType=HYBRID: каждая запись топологии начинается с количества узлов.
2D: треугольники, четырёхугольники, полигоны; 3D: тетраэдры (4),
пирамиды (5), призмы (6), гексаэдры (8).
Без MeshType: однородные квады в 2D, гексы в 3D; префикса размера нет.
MeshType=quad/hex/hexa также выбирает однородный вариант.
У квадов и четырёхугольных оснований объёмных элементов порядок узлов
тензорный: 0,1,2,3 переводятся в циклический 0,1,3,2; верх гекса аналогично.
Треугольные основания призм и тетраэдры используют обычную симплексную
нумерацию. В bctopo вершины уже перечислены по контуру, затем идёт ID метки.
3D произвольные многогранники из этого формата пока не читаются: одного
списка узлов недостаточно для восстановления их граней.
label.txt: необязательное число записей, затем ID NAME [aliases...] #comment.
Используется первое имя; дополнительные слова не становятся типами ГУ.
Внешние грани должны быть перечислены полностью, без повторов; каждому
используемому ID нужно имя. Неполная граница вызывает ошибку.
Варианты *_per, буферные зоны и периодические соответствия пока отклоняются.
```

Gmsh:
```text
MSH 2.2 и 4.1, ASCII и binary, оба порядка байтов, data-size=8.
Разреженные номера узлов и элементов, PhysicalNames, Entities,
параметрические координаты узлов (дополнительные параметры пропускаются).
Линейные точки, отрезки, треугольники, четырёхугольники, тетраэдры,
гексаэдры, треугольные призмы, пирамиды.
Размерность определяется по максимальной размерности элементов.
Несколько физических групп у одной граничной сущности отклоняются.
Высокие порядки, версии MSH 4.0/4.2, периодические и разбитые на разделы
сетки пока отклоняются. Неизвестные бинарные секции отклоняются;
дополнительные ASCII-секции пропускаются, кроме связности разделов/периодики.
```

CGNS (через библиотеку CGNS):
```text
ADF и HDF5, одна выбранная база и зона.
Если баз/зон несколько, необходим явный --base/--zone; объединения зон нет.
Структурированные 1D/2D/3D сетки преобразуются в отрезки/квады/гексы.
Неструктурированные линейные NODE/BAR_2/TRI_3/QUAD_4/TETRA_4/HEXA_8/
PENTA_6/PYRA_5, секции MIXED, полигоны NGON_n в 2D,
многогранники NGON_n + NFACE_n в 3D со знаковыми ссылками на грани.
BC PointList/PointRange и прежние ElementList/ElementRange.
Для неструктурированных сеток: Vertex и ссылки на граничные элементы
FaceCenter/EdgeCenter. Для структурированных BC: только Vertex.
Декартовы CoordinateX/Y/Z; недостающие неиспользуемые координаты = 0.
Межзонная/периодическая связность, высокие порядки и NGON-объёмы
без NFACE пока отклоняются. Имена секций Elements_t не считаются BC.
Читается исходная сетка GridCoordinates, без временных состояний решения.
```

Сборка через CMake 3.30+ из корня проекта с GNU Make в Linux и Ninja в Windows
```text
cmake --preset machine
cmake --build --preset machine --target mesh_converter converter_tests
ctest --preset machine -R "^converter$" -V
```
В Windows и Linux CMake по умолчанию собирает статические HDF5 и CGNS
из third_party. Для своей установки задайте AERO_CGNS_PREFIX в
cmake/Machine.local.cmake. Поддержку CGNS отключает AERO_CGNS OFF.
Подробности в cmake/README.md.

Дополнительные цели собирают тестовую программу и запускают CTest
```text
cmake --build --preset machine --target converter-test
cmake --preset windows-cpu-debug
cmake --build --preset windows-cpu-debug --target converter-debug-test
```
Для Linux используйте linux-cpu-debug. Для проверки без CGNS задайте
AERO_CGNS OFF в cmake/Machine.local.cmake и повторите конфигурацию.

Разделение кода:
```text
converter.h      публичные функции чтения и параметры
topology.cpp     общая сборка топологии и меток
gmsh.cpp         чтение MSH
cgns.cpp         адаптер CGNS, отключаемый при сборке
another.cpp     чтение текстовых сеток another
main.cpp         точка входа
cli.h, cli.cpp   разбор командной строки и справка
converter_tests.cpp  модульные и интеграционные тесты
```

Спецификации:
```text
https://gmsh.info/doc/texinfo/gmsh.html#MSH-file-format
https://cgns.org/cgns-archives/CGNS_docs_current/midlevel/grid.html
https://cgns.org/cgns-archives/CGNS_docs_current/midlevel/bc.html
```
Сторонние библиотеки:
```text
https://github.com/CGNS/CGNS/releases/tag/v4.4.0
https://github.com/HDFGroup/hdf5/releases/tag/hdf5_1.14.6
```
Лицензии сохранены в исходных архивах third_party; при распространении
библиотек/исполняемых файлов необходимо прилагать требуемые ими уведомления.
