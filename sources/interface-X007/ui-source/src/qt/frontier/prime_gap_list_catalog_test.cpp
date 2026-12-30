#include "prime_gap_list_catalog.h"

#include <QBuffer>
#include <QFile>

#include <cstdlib>
#include <iostream>

namespace {
void require(bool ok, const char* message) { if (!ok) { std::cerr << message << '\n'; std::exit(1); } }
QByteArray row(const char* discoverer, const char* start, const char* merit = "30.5000") {
    return QByteArray("INSERT INTO gaps VALUES(8350,1,'P','F','C','") + discoverer + "',2017," + merit + ",87,'" + start + "');\n";
}
}

int main(int argc, char** argv)
{
    if (argc == 2) {
        QFile official(QString::fromLocal8Bit(argv[1]));
        require(official.open(QIODevice::ReadOnly), "official snapshot unavailable");
        PrimeGapListCatalog officialCatalog;
        const auto officialReport = officialCatalog.ingestSql(&official);
        std::cout << "lines=" << officialReport.lines
                  << " candidates=" << officialReport.candidates
                  << " accepted=" << officialReport.accepted
                  << " duplicates=" << officialReport.duplicates
                  << " rejected=" << officialReport.rejected << '\n';
        for (const QString& error : officialReport.errors)
            std::cout << "error=" << error.toStdString() << '\n';
        require(officialReport.accepted >= 100, "official Gapcoin catalogue unexpectedly small");
        require(officialReport.rejected <= 32, "official catalogue rejection budget exceeded");
        return 0;
    }
    QByteArray sql("CREATE TABLE gaps (...);\n");
    sql += row("Gapcoin", "29370323406802259015", "41.9388");
    sql += row("Other", "1001", "99.0");
    sql += row("someone (GAPCOIN)", "2003", "30.0");
    sql += row("Gapcoin", "21277485500092851873569581012180042755326429756511749438912947418036792573134316986531254067293512377771550334840316553507713 * 263# / 210 - 5670", "28.1665");
    sql += row("Gapcoin", "29370323406802259015", "41.9388"); // duplicate stable key
    sql += "INSERT INTO gaps VALUES(1,0,'C','F','C','Gapcoin',2017,NaN,1,'9');\n";
    sql += "INSERT INTO gaps VALUES(1,0,'C','F','C','Gapcoin',2017,20.0,1,'not-a-prime');\n";
    sql += "INSERT INTO gaps VALUES(1,0,'C','F','C','Gapcoin',2017,20.0,1,'9'\n";
    QBuffer input(&sql); require(input.open(QIODevice::ReadOnly), "buffer unavailable");
    PrimeGapListCatalog catalog; const auto report = catalog.ingestSql(&input, 4096);
    require(report.accepted == 3 && report.duplicates == 1 && report.rejected == 3, "parse/dedup/rejection accounting failure");
    require(catalog.entries().first().stableKey() == "29370323406802259015:8350", "stable key failure");
    const auto m30 = catalog.filtered(PrimeGapListMeritBand::M30); require(m30.size() == 2 && m30.first().merit == 41.9388, "M30 filter/sort failure");
    require(catalog.filtered(PrimeGapListMeritBand::M41939).isEmpty(), "M41.939 threshold incorrect");
    require(catalog.filtered(PrimeGapListMeritBand::Custom, 40.0).size() == 1, "custom filter failure");
    QByteArray giant(600, 'x'); QBuffer hostile(&giant); require(hostile.open(QIODevice::ReadOnly), "hostile buffer unavailable");
    const auto hostileReport = catalog.ingestSql(&hostile, 256); require(hostileReport.oversized == 1, "bounded stream failure");
    return 0;
}
