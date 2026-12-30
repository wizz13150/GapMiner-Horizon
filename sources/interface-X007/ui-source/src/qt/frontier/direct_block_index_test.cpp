#include "direct_block_index.h"

#include <QDir>
#include <QFile>
#include <QTemporaryDir>

#include <cstdlib>
#include <iostream>

namespace {
void append16(QByteArray& bytes, quint16 value)
{
    bytes.append(char(value)); bytes.append(char(value >> 8));
}
void append32(QByteArray& bytes, quint32 value)
{
    for (int i = 0; i < 4; ++i) bytes.append(char(value >> (8 * i)));
}
void append64(QByteArray& bytes, quint64 value)
{
    for (int i = 0; i < 8; ++i) bytes.append(char(value >> (8 * i)));
}
void require(bool condition, const char* message)
{
    if (!condition) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
QByteArray fixture()
{
    QByteArray header;
    append32(header, 1);
    for (int i = 0; i < 32; ++i) header.append(char(i));
    for (int i = 32; i < 64; ++i) header.append(char(i));
    append32(header, 0x65f01234U);
    append64(header, (quint64(22) << 48) + 0x1234U);
    append32(header, 0xaabbccddU);
    require(header.size() == 84, "fixture hash material must be 84 bytes");
    append16(header, 512);
    header.append(char(3));
    header.append(QByteArray::fromHex("010203"));
    header.append(char(0)); // transaction vector size; scanner deliberately skips it
    QByteArray frame = QByteArray::fromHex("d1dfe6f9");
    append32(frame, quint32(header.size()));
    frame += header;
    return frame;
}
}

int main()
{
    QTemporaryDir temporary;
    require(temporary.isValid(), "temporary directory");
    QFile block(QDir(temporary.path()).filePath("blk00000.dat"));
    require(block.open(QIODevice::WriteOnly | QIODevice::NewOnly), "create fixture");
    const QByteArray bytes = fixture();
    require(block.write(bytes) == bytes.size(), "write fixture");
    block.close();

    auto report = ScanGapcoinBlockFilesReadOnly(temporary.path(), 8);
    require(report.errors.isEmpty(), "valid fixture must scan without errors");
    require(report.filesVisited == 1 && report.framesParsed == 1, "scan counts");
    require(report.retained.size() == 1, "one retained header");
    const auto& record = report.retained.constFirst();
    require(record.network == "mainnet", "mainnet magic");
    require(record.blockHash == "38523a31acbea04dbdeb5e28ea26564af2b5b6e9551cb24c64095f76b176d541",
            "legacy header double-SHA256");
    require(record.previousHash.startsWith("1f1e1d1c"), "uint256 display endian");
    require(record.shift == 512 && record.adderBytes == 3, "legacy shift/adder");
    require(record.adderHex == "010203", "serialized adder retained for local PoW reconstruction");
    require(record.difficultyQ48 == ((quint64(22) << 48) + 0x1234U), "Q48 difficulty");
    require(record.nonce == 0xaabbccddU, "nonce");

    // Positive endpoint correlation fixture.  The block hash is synthetic,
    // but retains the exact canonical 256-bit header representation used by
    // the local index.  Find a nearby valid encoded start without RPC or a
    // network call; the production decoder must then reproduce both ends.
    DirectBlockHeaderRecord scientific;
    scientific.blockHash = QStringLiteral("8000000000000000000000000000000000000000000000000000000000000000");
    scientific.shift = 14;
    scientific.adderHex = QStringLiteral("01");
    DirectBlockGapCoordinates coordinates;
    for (quint64 adder = 1; adder < 16384 && !coordinates.available; ++adder) {
        scientific.blockHash = QStringLiteral("8000000000000000000000000000000000000000000000000000000000000000");
        scientific.adderHex = QByteArray::number(adder & 0xff, 16).rightJustified(2, '0') +
            (adder > 0xff ? QByteArray::number((adder >> 8) & 0xff, 16).rightJustified(2, '0') : QByteArray{});
        coordinates = DecodeDirectBlockGap(scientific);
    }
    require(coordinates.available, "fixture must contain an exactly decodable scientific gap");
    require(DirectBlockGapMatches(scientific, coordinates.startPrime,
                                  static_cast<qint64>(coordinates.gapSize)),
            "exact endpoint and gap match");
    require(!DirectBlockGapMatches(scientific, coordinates.startPrime,
                                   static_cast<qint64>(coordinates.gapSize + 2)),
            "gap mismatch must not produce a match");
    require(!DirectBlockGapMatches(scientific, coordinates.startPrime + QStringLiteral("0"),
                                   static_cast<qint64>(coordinates.gapSize)),
            "endpoint mismatch must not produce a match");
    scientific.adderHex = QStringLiteral("zz");
    require(!DecodeDirectBlockGap(scientific).available,
            "malformed adder must fail closed");

    QFile tail(QDir(temporary.path()).filePath("blk00001.dat"));
    require(tail.open(QIODevice::WriteOnly | QIODevice::NewOnly), "create incomplete tail");
    tail.write(bytes.left(bytes.size() - 2));
    tail.close();
    report = ScanGapcoinBlockFilesReadOnly(temporary.path(), 8);
    require(report.framesParsed == 1 && report.incompleteTails == 1,
            "active append tail must be ignored without inventing a block");

    std::atomic_bool cancelled{true};
    report = ScanGapcoinBlockFilesReadOnly(temporary.path(), 8, &cancelled);
    require(report.cancelled && report.framesParsed == 0, "cancellation before scan");
    std::cout << "PASS direct blk*.dat read-only scanner\n";
}
