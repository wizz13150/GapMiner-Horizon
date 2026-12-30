#include "direct_block_index.h"

#include <QCryptographicHash>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>

#include <boost/multiprecision/cpp_int.hpp>

#include <algorithm>
#include <limits>
#include <string>
#include <utility>

namespace {
using boost::multiprecision::cpp_int;
constexpr quint32 kMaximumBlockBytes = 64U * 1024U * 1024U;
constexpr qsizetype kLegacyHashMaterialBytes = 84;
constexpr quint16 kMinimumPoWShift = 14;
constexpr quint16 kMaximumPoWShift = 1024;
constexpr quint64 kMaximumNextPrimeSteps = 2'000'000;

quint16 le16(const uchar* p)
{
    return quint16(p[0]) | (quint16(p[1]) << 8);
}

quint32 le32(const uchar* p)
{
    return quint32(p[0]) | (quint32(p[1]) << 8) | (quint32(p[2]) << 16) |
           (quint32(p[3]) << 24);
}

quint64 le64(const uchar* p)
{
    return quint64(le32(p)) | (quint64(le32(p + 4)) << 32);
}

QString reversedHex(const uchar* bytes, qsizetype size)
{
    QByteArray reversed(reinterpret_cast<const char*>(bytes), size);
    std::reverse(reversed.begin(), reversed.end());
    return QString::fromLatin1(reversed.toHex());
}

QString doubleSha256Display(const uchar* bytes, qsizetype size)
{
    const QByteArray first = QCryptographicHash::hash(
        QByteArrayView(reinterpret_cast<const char*>(bytes), size),
        QCryptographicHash::Sha256);
    QByteArray second = QCryptographicHash::hash(first, QCryptographicHash::Sha256);
    std::reverse(second.begin(), second.end());
    return QString::fromLatin1(second.toHex());
}

bool compactSize(const uchar*& cursor, const uchar* end, quint64* value)
{
    if (cursor >= end) return false;
    const quint8 prefix = *cursor++;
    if (prefix < 253) { *value = prefix; return true; }
    if (prefix == 253) {
        if (end - cursor < 2) return false;
        *value = le16(cursor); cursor += 2;
        return *value >= 253;
    }
    if (prefix == 254) {
        if (end - cursor < 4) return false;
        *value = le32(cursor); cursor += 4;
        return *value > std::numeric_limits<quint16>::max();
    }
    if (end - cursor < 8) return false;
    *value = le64(cursor); cursor += 8;
    return *value > std::numeric_limits<quint32>::max();
}

QString networkForMagic(const uchar* p)
{
    static const QByteArray mainnet = QByteArray::fromHex("d1dfe6f9");
    static const QByteArray testnet = QByteArray::fromHex("3a2d5ca3");
    static const QByteArray regtest = QByteArray::fromHex("fabfb5da");
    const QByteArrayView value(reinterpret_cast<const char*>(p), 4);
    if (value == mainnet) return QStringLiteral("mainnet");
    if (value == testnet) return QStringLiteral("testnet");
    if (value == regtest) return QStringLiteral("regtest");
    return {};
}

int blockFileNumber(const QFileInfo& info)
{
    static const QRegularExpression expression(QStringLiteral("^blk([0-9]+)\\.dat$"),
                                                QRegularExpression::CaseInsensitiveOption);
    const auto match = expression.match(info.fileName());
    return match.hasMatch() ? match.captured(1).toInt() : std::numeric_limits<int>::max();
}

bool parseHexInteger(const QString& text, cpp_int* value)
{
    if (!value || text.size() != 64) return false;
    cpp_int parsed = 0;
    for (const QChar character : text) {
        const ushort code = character.toLower().unicode();
        unsigned digit = 0;
        if (code >= u'0' && code <= u'9') digit = code - u'0';
        else if (code >= u'a' && code <= u'f') digit = code - u'a' + 10;
        else return false;
        parsed <<= 4;
        parsed += digit;
    }
    *value = std::move(parsed);
    return true;
}

bool parseAdder(const QString& text, cpp_int* value)
{
    if (!value || text.isEmpty() || (text.size() & 1) != 0 || text.size() > 8192)
        return false;
    cpp_int parsed = 0;
    // The wire adder is imported little-endian by Gapcoin's PoW codec.
    for (int pos = text.size() - 2; pos >= 0; pos -= 2) {
        bool ok = false;
        const unsigned byte = text.mid(pos, 2).toUInt(&ok, 16);
        if (!ok) return false;
        parsed <<= 8;
        parsed += byte;
    }
    *value = std::move(parsed);
    return true;
}

cpp_int modularPow(cpp_int base, cpp_int exponent, const cpp_int& modulus)
{
    cpp_int result = 1;
    base %= modulus;
    while (exponent > 0) {
        if ((exponent & 1) != 0) result = (result * base) % modulus;
        exponent >>= 1;
        if (exponent != 0) base = (base * base) % modulus;
    }
    return result;
}

bool probablePrime(const cpp_int& value)
{
    static constexpr unsigned smallPrimes[] = {
        2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
        53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109,
        113, 127, 131, 137};
    if (value < 2) return false;
    for (const unsigned prime : smallPrimes) {
        if (value == prime) return true;
        if ((value % prime) == 0) return false;
    }
    cpp_int d = value - 1;
    unsigned powersOfTwo = 0;
    while ((d & 1) == 0) { d >>= 1; ++powersOfTwo; }
    // This is deliberately the same 25-round confidence level used by the
    // Gapcoin consensus PoW implementation (mpz_probab_prime_p(..., 25)).
    static constexpr unsigned bases[] = {
        139, 149, 157, 163, 167, 173, 179, 181, 191, 193, 197,
        199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263,
        269, 271, 277};
    for (const unsigned baseValue : bases) {
        const cpp_int base = baseValue;
        if (base >= value) continue;
        cpp_int x = modularPow(base, d, value);
        if (x == 1 || x == value - 1) continue;
        bool witnessPassed = false;
        for (unsigned round = 1; round < powersOfTwo; ++round) {
            x = (x * x) % value;
            if (x == value - 1) { witnessPassed = true; break; }
        }
        if (!witnessPassed) return false;
    }
    return true;
}

QString decimal(const cpp_int& value)
{
    return QString::fromStdString(value.convert_to<std::string>());
}
} // namespace

DirectBlockScanReport ScanGapcoinBlockFilesReadOnly(const QString& blocksDirectory,
                                                     qsizetype maximumRetained,
                                                     std::atomic_bool* cancel,
                                                     DirectBlockProgress progress)
{
    DirectBlockScanReport report;
    report.blocksDirectory = QDir(blocksDirectory).absolutePath();
    QElapsedTimer timer;
    timer.start();
    if (maximumRetained < 1 || maximumRetained > 100000) {
        report.errors << QStringLiteral("maximumRetained must be within 1..100000");
        return report;
    }
    QDir directory(blocksDirectory);
    if (!directory.exists()) {
        report.errors << QStringLiteral("blocks directory does not exist");
        return report;
    }
    auto files = directory.entryInfoList({QStringLiteral("blk*.dat")}, QDir::Files,
                                         QDir::Name | QDir::IgnoreCase);
    std::sort(files.begin(), files.end(), [](const QFileInfo& left, const QFileInfo& right) {
        const int ln = blockFileNumber(left), rn = blockFileNumber(right);
        return ln == rn ? left.fileName() < right.fileName() : ln < rn;
    });
    report.retained.reserve(maximumRetained);
    quint64 lastProgress = 0;
    for (const QFileInfo& info : files) {
        if (cancel && cancel->load(std::memory_order_relaxed)) { report.cancelled = true; break; }
        QFile file(info.absoluteFilePath());
        if (!file.open(QIODevice::ReadOnly)) {
            report.errors << QStringLiteral("cannot open %1 read-only").arg(info.fileName());
            continue;
        }
        const qint64 snapshotBytes = file.size();
        if (snapshotBytes <= 0) { ++report.filesVisited; continue; }
        uchar* mapped = file.map(0, snapshotBytes, QFileDevice::MapPrivateOption);
        if (!mapped) {
            report.errors << QStringLiteral("cannot memory-map %1").arg(info.fileName());
            continue;
        }
        ++report.filesVisited;
        report.bytesMapped += quint64(snapshotBytes);
        const uchar* cursor = mapped;
        const uchar* const mappedEnd = mapped + snapshotBytes;
        while (mappedEnd - cursor >= 8) {
            if (cancel && cancel->load(std::memory_order_relaxed)) { report.cancelled = true; break; }
            const quint64 frameOffset = quint64(cursor - mapped);
            const QString network = networkForMagic(cursor);
            if (network.isEmpty()) {
                ++report.corruptFrames;
                report.errors << QStringLiteral("unknown network magic at %1:%2")
                                     .arg(info.fileName()).arg(frameOffset);
                break;
            }
            const quint32 blockBytes = le32(cursor + 4);
            cursor += 8;
            if (blockBytes < 87 || blockBytes > kMaximumBlockBytes) {
                ++report.corruptFrames;
                report.errors << QStringLiteral("invalid block size at %1:%2")
                                     .arg(info.fileName()).arg(frameOffset);
                break;
            }
            if (quint64(mappedEnd - cursor) < blockBytes) {
                ++report.incompleteTails;
                break; // active wallet may still be appending this final frame
            }
            const uchar* const header = cursor;
            const uchar* const blockEnd = cursor + blockBytes;
            if (blockEnd - header < kLegacyHashMaterialBytes + 3) {
                ++report.corruptFrames;
                break;
            }
            const quint16 shift = le16(header + kLegacyHashMaterialBytes);
            const uchar* variable = header + kLegacyHashMaterialBytes + 2;
            quint64 adderBytes = 0;
            if (shift == 0xffff || !compactSize(variable, blockEnd, &adderBytes) ||
                adderBytes > 4096 || quint64(blockEnd - variable) < adderBytes) {
                ++report.corruptFrames;
                report.errors << QStringLiteral("invalid legacy header at %1:%2")
                                     .arg(info.fileName()).arg(frameOffset);
                break;
            }
            DirectBlockHeaderRecord record;
            record.streamOrdinal = report.framesParsed;
            record.network = network;
            record.fileName = info.fileName();
            record.frameOffset = frameOffset;
            record.blockBytes = blockBytes;
            record.blockHash = doubleSha256Display(header, kLegacyHashMaterialBytes);
            record.previousHash = reversedHex(header + 4, 32);
            record.blockUtc = QDateTime::fromSecsSinceEpoch(le32(header + 68), QTimeZone::UTC);
            record.difficultyQ48 = le64(header + 72);
            record.nonce = le32(header + 80);
            record.shift = shift;
            record.adderBytes = quint32(adderBytes);
            record.adderHex = QString::fromLatin1(
                QByteArray(reinterpret_cast<const char*>(variable), qsizetype(adderBytes)).toHex());
            const qsizetype slot = qsizetype(report.framesParsed % quint64(maximumRetained));
            if (report.retained.size() < maximumRetained) report.retained.push_back(record);
            else report.retained[slot] = record;
            ++report.framesParsed;
            cursor = blockEnd;
            if (progress && report.framesParsed - lastProgress >= 50000) {
                lastProgress = report.framesParsed;
                progress(report.framesParsed, report.bytesMapped);
            }
        }
        file.unmap(mapped);
        if (report.cancelled) break;
    }
    if (report.framesParsed > quint64(maximumRetained) && !report.retained.isEmpty()) {
        const qsizetype oldest = qsizetype(report.framesParsed % quint64(maximumRetained));
        std::rotate(report.retained.begin(), report.retained.begin() + oldest,
                    report.retained.end());
    }
    report.elapsedMilliseconds = timer.elapsed();
    return report;
}

DirectBlockGapCoordinates DecodeDirectBlockGap(const DirectBlockHeaderRecord& record)
{
    DirectBlockGapCoordinates result;
    if (record.shift < kMinimumPoWShift || record.shift > kMaximumPoWShift) {
        result.error = QStringLiteral("PoW shift is outside the consensus range 14..1024");
        return result;
    }
    cpp_int hash;
    if (!parseHexInteger(record.blockHash, &hash) || (hash & (cpp_int(1) << 255)) == 0) {
        result.error = QStringLiteral("block hash is not a canonical 256-bit PoW hash");
        return result;
    }
    cpp_int adder;
    if (!parseAdder(record.adderHex, &adder)) {
        result.error = QStringLiteral("serialized PoW adder is missing or malformed");
        return result;
    }
    if (adder != 0 && boost::multiprecision::msb(adder) >= record.shift) {
        result.error = QStringLiteral("PoW adder is not smaller than 2^shift");
        return result;
    }
    const cpp_int start = (hash << record.shift) + adder;
    if (!probablePrime(start)) {
        result.error = QStringLiteral("encoded PoW start is composite; no scientific gap is admitted");
        return result;
    }
    cpp_int next = start + 2;
    if ((start & 1) == 0) next = start + 1;
    quint64 steps = 0;
    while (steps++ < kMaximumNextPrimeSteps && !probablePrime(next)) next += 2;
    if (steps > kMaximumNextPrimeSteps) {
        result.error = QStringLiteral("next-prime search exceeded the local safety bound");
        return result;
    }
    const cpp_int gap = next - start;
    if (gap > std::numeric_limits<quint64>::max()) {
        result.error = QStringLiteral("gap size does not fit the published integer format");
        return result;
    }
    result.available = true;
    result.startPrime = decimal(start);
    result.nextPrime = decimal(next);
    result.gapSize = gap.convert_to<quint64>();
    return result;
}

bool DirectBlockGapMatches(const DirectBlockHeaderRecord& record,
                           const QString& startPrime,
                           qint64 gapSize,
                           DirectBlockGapCoordinates* coordinates)
{
    if (gapSize <= 0 || startPrime.isEmpty()) return false;
    const DirectBlockGapCoordinates decoded = DecodeDirectBlockGap(record);
    if (coordinates) *coordinates = decoded;
    return decoded.available && decoded.startPrime == startPrime &&
        decoded.gapSize == static_cast<quint64>(gapSize);
}
