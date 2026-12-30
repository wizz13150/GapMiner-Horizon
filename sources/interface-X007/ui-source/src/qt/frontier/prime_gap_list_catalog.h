#pragma once

#include <QByteArray>
#include <QIODevice>
#include <QSet>
#include <QString>
#include <QVector>

#include <algorithm>

// Directly represents the scientific fields published by the Prime Gap List.
// startPrime preserves the published token byte-for-byte (decimal integer or
// a bounded arithmetic expression such as coefficient * 263# / 210 - 5670).
// No fixed-width integer loses historical endpoints.
struct PrimeGapListEntry {
    qint64 gapSize{0};
    bool isMax{false};
    QString gapCertificate;
    QString discoverer;
    int year{0};
    double merit{0.0};
    int primeDigits{0};
    QString startPrime;

    QString stableKey() const { return startPrime + ':' + QString::number(gapSize); }
    bool hasDecimalStartPrime() const {
        return !startPrime.isEmpty() &&
            std::all_of(startPrime.cbegin(), startPrime.cend(),
                        [](QChar c) { return c >= u'0' && c <= u'9'; });
    }
};

enum class PrimeGapListMeritBand {
    All,
    M25,
    M30,
    M35,
    M40,
    M41939,
    Custom,
};

struct PrimeGapListParseReport {
    quint64 lines{0};
    quint64 candidates{0};
    quint64 accepted{0};
    quint64 duplicates{0};
    quint64 rejected{0};
    quint64 oversized{0};
    QStringList errors; // bounded diagnostic sample, never full input content
};

class PrimeGapListCatalog {
public:
    // SQL-only, local, bounded streaming ingestion.  It neither opens URLs nor
    // makes RPC calls.  Existing entries remain available after an error.
    PrimeGapListParseReport ingestSql(QIODevice* source, qint64 maxLineBytes = 1 << 20);
    const QVector<PrimeGapListEntry>& entries() const { return m_entries; }
    QVector<PrimeGapListEntry> filtered(PrimeGapListMeritBand band,
                                        double customMinimum = 0.0) const;
    void clear();

private:
    bool ingestLine(const QByteArray& line, PrimeGapListParseReport* report, QString* failure);
    QVector<PrimeGapListEntry> m_entries;
    QSet<QString> m_keys;
};

double PrimeGapListMinimumMerit(PrimeGapListMeritBand band, double customMinimum = 0.0);
