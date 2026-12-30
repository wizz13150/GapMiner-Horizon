#include "prime_gap_list_catalog.h"

#include <QSet>

#include <algorithm>
#include <cmath>

namespace {
constexpr int kGapColumnCount = 10;
constexpr int kMaxErrorSamples = 16;

void addError(PrimeGapListParseReport* report, const QString& error)
{
    if (report->errors.size() < kMaxErrorSamples) report->errors.push_back(error);
}

bool parseSqlValues(const QByteArray& bytes, QVector<QByteArray>* out, QString* error)
{
    out->clear();
    int pos = 0;
    const auto fail = [error](const char* what) { if (error) *error = QString::fromLatin1(what); return false; };
    while (pos < bytes.size()) {
        while (pos < bytes.size() && (bytes[pos] == ' ' || bytes[pos] == '\t')) ++pos;
        if (pos >= bytes.size()) return fail("missing SQL value");
        QByteArray value;
        if (bytes[pos] == '\'') {
            ++pos;
            bool closed = false;
            while (pos < bytes.size()) {
                if (bytes[pos] != '\'') { value += bytes[pos++]; continue; }
                if (pos + 1 < bytes.size() && bytes[pos + 1] == '\'') { value += '\''; pos += 2; continue; }
                ++pos; closed = true; break;
            }
            if (!closed) return fail("unterminated SQL quote");
        } else {
            const int start = pos;
            while (pos < bytes.size() && bytes[pos] != ',') ++pos;
            value = bytes.mid(start, pos - start).trimmed();
            if (value.isEmpty()) return fail("empty unquoted SQL value");
        }
        out->push_back(value);
        while (pos < bytes.size() && (bytes[pos] == ' ' || bytes[pos] == '\t')) ++pos;
        if (pos == bytes.size()) break;
        if (bytes[pos] != ',') return fail("expected SQL comma");
        ++pos;
    }
    return true;
}

bool parseInteger(const QByteArray& text, qint64* value)
{
    bool ok = false; const qint64 parsed = text.trimmed().toLongLong(&ok);
    if (!ok) return false; *value = parsed; return true;
}

bool isGapcoinDiscoverer(const QString& discoverer)
{
    const QString normalized = discoverer.trimmed().toCaseFolded();
    return normalized == "gapcoin" || normalized.endsWith("(gapcoin)");
}
} // namespace

double PrimeGapListMinimumMerit(PrimeGapListMeritBand band, double customMinimum)
{
    switch (band) {
    case PrimeGapListMeritBand::All: return 0.0;
    case PrimeGapListMeritBand::M25: return 25.0;
    case PrimeGapListMeritBand::M30: return 30.0;
    case PrimeGapListMeritBand::M35: return 35.0;
    case PrimeGapListMeritBand::M40: return 40.0;
    case PrimeGapListMeritBand::M41939: return 41.939;
    case PrimeGapListMeritBand::Custom: return std::isfinite(customMinimum) ? std::max(0.0, customMinimum) : 0.0;
    }
    return 0.0;
}

void PrimeGapListCatalog::clear() { m_entries.clear(); m_keys.clear(); }

bool PrimeGapListCatalog::ingestLine(const QByteArray& raw, PrimeGapListParseReport* report, QString* failure)
{
    const QByteArray line = raw.trimmed();
    constexpr auto prefix = "INSERT INTO gaps VALUES(";
    if (!line.startsWith(prefix)) return true; // schema/credits/comments are irrelevant and valid
    ++report->candidates;
    if (!line.endsWith(");")) { if (failure) *failure = "gaps INSERT lacks closing );"; return false; }
    constexpr int prefixSize = 24; // strlen("INSERT INTO gaps VALUES(")
    const QByteArray payload = line.mid(prefixSize, line.size() - prefixSize - 2);
    QVector<QByteArray> fields;
    if (!parseSqlValues(payload, &fields, failure) || fields.size() != kGapColumnCount) {
        if (failure && failure->isEmpty()) *failure = QString("expected %1 gap columns").arg(kGapColumnCount);
        return false;
    }
    qint64 gap = 0; qint64 maximum = 0; qint64 year = 0; qint64 digits = 0;
    bool meritOk = false; const double merit = fields[7].toDouble(&meritOk);
    if (!parseInteger(fields[0], &gap) || gap <= 0 || !parseInteger(fields[1], &maximum) ||
        (maximum != 0 && maximum != 1) || !parseInteger(fields[6], &year) || year < -10000 || year > 10000 ||
        !meritOk || !std::isfinite(merit) || merit <= 0.0 || !parseInteger(fields[8], &digits) || digits <= 0 || digits > 10000000) {
        if (failure) *failure = "invalid scientific numeric field";
        return false;
    }
    const QString discoverer = QString::fromUtf8(fields[5]);
    if (!isGapcoinDiscoverer(discoverer)) return true;
    const QString start = QString::fromUtf8(fields[9]);
    const bool decimal = !start.isEmpty() &&
        std::all_of(start.cbegin(), start.cend(),
            [](QChar c) { return c >= u'0' && c <= u'9'; });
    const bool boundedExpression = !start.isEmpty() && start.size() <= 16384 &&
        std::any_of(start.cbegin(), start.cend(), [](QChar c) { return c.isDigit(); }) &&
        std::all_of(start.cbegin(), start.cend(), [](QChar c) {
            return c.isDigit() || c == u' ' || c == u'\t' || c == u'*' || c == u'/' ||
                   c == u'+' || c == u'-' || c == u'^' || c == u'#' || c == u'(' || c == u')';
        });
    if ((!decimal && !boundedExpression) ||
        (decimal && start.size() > 1 && start.startsWith(u'0'))) {
        if (failure) *failure = "invalid startprime token";
        return false;
    }
    PrimeGapListEntry entry{gap, maximum == 1, QString::fromUtf8(fields[4]), discoverer, static_cast<int>(year), merit, static_cast<int>(digits), start};
    const QString key = entry.stableKey();
    if (m_keys.contains(key)) { ++report->duplicates; return true; }
    m_keys.insert(key); m_entries.push_back(std::move(entry)); ++report->accepted;
    return true;
}

PrimeGapListParseReport PrimeGapListCatalog::ingestSql(QIODevice* source, qint64 maxLineBytes)
{
    PrimeGapListParseReport report;
    if (!source || !source->isOpen() || !source->isReadable() || maxLineBytes < 256) {
        report.rejected = 1; addError(&report, "source not readable or unsafe line limit"); return report;
    }
    while (!source->atEnd()) {
        ++report.lines;
        QByteArray line = source->readLine(maxLineBytes + 1);
        // QIODevice::readLine(max) may return max-1 payload bytes, so an
        // unterminated line at the bound is already unsafe and is discarded.
        if (line.size() >= maxLineBytes && !line.endsWith('\n')) {
            ++report.oversized; ++report.rejected; addError(&report, QString("line %1 exceeds configured bound").arg(report.lines));
            while (!source->atEnd() && !line.endsWith('\n')) line = source->readLine(maxLineBytes + 1);
            continue;
        }
        QString failure;
        if (!ingestLine(line, &report, &failure)) { ++report.rejected; addError(&report, QString("line %1: %2").arg(report.lines).arg(failure)); }
    }
    return report;
}

QVector<PrimeGapListEntry> PrimeGapListCatalog::filtered(PrimeGapListMeritBand band, double customMinimum) const
{
    const double minimum = PrimeGapListMinimumMerit(band, customMinimum);
    QVector<PrimeGapListEntry> result;
    for (const auto& entry : m_entries) if (entry.merit >= minimum) result.push_back(entry);
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return a.merit == b.merit ? a.stableKey() < b.stableKey() : a.merit > b.merit;
    });
    return result;
}
