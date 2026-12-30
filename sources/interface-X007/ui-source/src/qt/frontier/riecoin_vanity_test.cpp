#include "riecoin_vanity.h"
#include <bech32.h>

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QFile>
#include <QProcess>
#include <QTemporaryDir>
#include <QThread>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <aclapi.h>
#endif

using namespace riecoin::vanity;
using Bytes = std::array<unsigned char, 32>;
namespace {
void require(bool ok, const char* fixedMessage)
{
    if (!ok) { std::cerr << "FAIL " << fixedMessage << '\n'; std::exit(1); }
}
bool wait(Search& search, int timeoutMs = 10000)
{
    QElapsedTimer t; t.start();
    while (search.snapshot().running && t.elapsed() < timeoutMs) QThread::msleep(1);
    return !search.snapshot().running;
}
QString coreEncode(const Bytes& key)
{
    std::vector<uint8_t> symbols{1};
    int bits = 0; uint32_t acc = 0;
    for (auto b : key) {
        acc = (acc << 8) | b; bits += 8;
        while (bits >= 5) { bits -= 5; symbols.push_back((acc >> bits) & 31); }
    }
    symbols.push_back((acc << (5 - bits)) & 31);
    return QString::fromStdString(bech32::Encode(bech32::Encoding::BECH32M, "ric", symbols));
}
bool privateAccessOnly(const QString& path)
{
#ifdef _WIN32
    PSID owner{}; PACL acl{}; PSECURITY_DESCRIPTOR sd{};
    const auto native = path.toStdWString();
    if (GetNamedSecurityInfoW(native.c_str(), SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                             &owner, nullptr, &acl, nullptr, &sd) != ERROR_SUCCESS) return false;
    SECURITY_DESCRIPTOR_CONTROL control{}; DWORD revision{};
    bool ok = acl && acl->AceCount == 2 && GetSecurityDescriptorControl(sd, &control, &revision) && (control & SE_DACL_PROTECTED);
    unsigned char systemSid[SECURITY_MAX_SID_SIZE]; DWORD sidSize = sizeof(systemSid);
    ok &= CreateWellKnownSid(WinLocalSystemSid, nullptr, systemSid, &sidSize) != 0;
    for (DWORD i = 0; ok && i < acl->AceCount; ++i) {
        void* raw{}; ok = GetAce(acl, i, &raw) != 0;
        if (!ok) break;
        const auto* ace = static_cast<ACCESS_ALLOWED_ACE*>(raw);
        PSID sid = const_cast<DWORD*>(&ace->SidStart);
        ok = ace->Header.AceType == ACCESS_ALLOWED_ACE_TYPE &&
             (EqualSid(sid, owner) || EqualSid(sid, systemSid));
    }
    LocalFree(sd);
    return ok;
#else
    return !(QFile::permissions(path) & (QFileDevice::ReadGroup | QFileDevice::WriteGroup | QFileDevice::ReadOther | QFileDevice::WriteOther));
#endif
}
}

int main(int argc, char** argv)
{
    QCoreApplication app(argc, argv);
    QString error;
    Bytes scalar{};
    require(!KeyMaterial::fromScalar(scalar, KeyType::RawTr, error), "zero scalar rejected");
    scalar.fill(255);
    require(!KeyMaterial::fromScalar(scalar, KeyType::Tr, error), "out-of-range scalar rejected");
    const auto order = QByteArray::fromHex("fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141");
    std::copy_n(reinterpret_cast<const unsigned char*>(order.constData()), 32, scalar.begin());
    require(!KeyMaterial::fromScalar(scalar, KeyType::RawTr, error), "exact group order rejected");
    --scalar.back();
    require(KeyMaterial::fromScalar(scalar, KeyType::RawTr, error) != nullptr, "group order minus one accepted");
    Bytes reference{};
    const QString referenceAddress = QStringLiteral("ric1pe6snuzklt5gkfc3l9lek0yav364ssykakqrxgn2f2vnr9m6s2g7slydfez");
    require(decodeAddress(referenceAddress, reference), "operator public address decodes");
    require(encodeAddress(reference) == referenceAddress, "operator address re-encodes");
    auto badAddress = referenceAddress; badAddress.back() = QLatin1Char('q');
    require(!decodeAddress(badAddress, reference), "bad checksum rejected");
    require(!decodeAddress(referenceAddress.toUpper(), reference), "noncanonical case rejected");
    Pattern p;
    for (const auto* impossible : {"abc", "CAT", "o", "1", "ric1q", "cat "})
        require(!Pattern::compile(QString::fromLatin1(impossible), {}, p, error), "invalid alphabet rejected");
    require(!Pattern::compile(QString(59, QLatin1Char('q')), {}, p, error), "long pattern rejected");
    require(!Pattern::compile(QString(58, QLatin1Char('q')), QStringLiteral("s"), p, error), "overlap rejected");
    require(!Pattern::compile(QString(52, QLatin1Char('p')), {}, p, error), "padding rejected");
    require(Pattern::compile(referenceAddress, {}, p, error), "full compatible reference pattern accepted");
    require(p.constrainedBits == 256 && p.matches(reference), "full pattern bit rank");
    require(!Pattern::compile(badAddress, {}, p, error), "full bad checksum impossible immediately");
    require(!Pattern::compile(encodeAddress(Bytes{}), {}, p, error), "full non-curve output key rejected");

    // Property comparison with the repository Core encoder and plain string matching.
    // This PRNG creates PUBLIC payload test data only; not production/private keys.
    std::mt19937_64 random(0x09220260826ULL);
    for (int trial = 0; trial < 160; ++trial) {
        Bytes key{};
        for (auto& x : key) x = random() & 255;
        const auto address = coreEncode(key);
        require(encodeAddress(key) == address, "optimized vs Core bech32 encoder");
        // Partial constraints stay within ordinary unconstrained curve domain.
        const int prefixSize = random() % 20, suffixSize = random() % 20;
        const QString prefix = address.mid(5, prefixSize), suffix = address.right(suffixSize);
        require(Pattern::compile(prefix, suffix, p, error), "valid random constraints accepted");
        require(p.matches(key), "own constrained payload matches");
        for (int j = 0; j < 30; ++j) {
            for (auto& x : key) x = random() & 255;
            const auto other = coreEncode(key);
            require(p.matches(key) == (other.mid(5).startsWith(prefix) && other.endsWith(suffix)), "compiled match exact equivalence");
        }
    }
    require(Pattern::compile(QStringLiteral("cat"), {}, p, error) && p.constrainedBits == 15, "prefix expected-work rank");
    require(Pattern::compile({}, QStringLiteral("ace"), p, error) && p.constrainedBits == 15, "suffix expected-work rank");

    QTemporaryDir temp;
    require(temp.isValid(), "isolated backup directory");
    int oracleCount = 0;
    for (auto type : {KeyType::RawTr, KeyType::Tr}) {
        for (int i = 1; i <= 6; ++i) {
            scalar.fill(0); scalar[31] = i;
            auto key = KeyMaterial::fromScalar(scalar, type, error);
            require(key && key->verifyOwnership(), "deterministic scalar ownership proof");
            const auto backup = temp.filePath(QStringLiteral("fixture-%1-%2.txt").arg(int(type)).arg(i));
            require(key->exportBackup(backup, error), "private backup export");
            require(privateAccessOnly(backup), "private backup owner-only ACL/mode");
            require(!key->exportBackup(backup, error), "existing backup never overwritten");
            auto restored = KeyMaterial::restoreBackup(backup, error);
            require(restored && restored->address() == key->address() && restored->publicDescriptor() == key->publicDescriptor() && restored->type() == type, "private backup restoration");
            require(restored->verifyOwnership(), "restored key can sign");
            if (argc == 3) {
                QProcess oracle;
                oracle.setProgram(QString::fromLocal8Bit(argv[1]));
                oracle.setArguments({QStringLiteral(RIECOIN_VANITY_ORACLE), QString::fromLocal8Bit(argv[2]), backup});
                oracle.start();
                require(oracle.waitForFinished(15000) && oracle.exitCode() == 0 &&
                        oracle.readAllStandardOutput().trimmed() == "RIECOIN_CORE_PYTHON_ORACLE_PASS", "independent Core Python oracle");
                ++oracleCount;
            }
        }
    }
    // Corrupt public metadata only; no backup contents are ever written to stdout.
    const auto fixture = temp.filePath(QStringLiteral("fixture-0-1.txt"));
    {
        QFile f(fixture);
        const auto addressStart = QByteArrayLiteral("HORIZON-RIECOIN-VANITY-1\nnetwork=ric-mainnet\naddress=").size();
        require(f.open(QIODevice::ReadWrite) && f.seek(addressStart + 10) && f.write("b", 1) == 1, "corrupt public metadata fixture");
    }
    require(!KeyMaterial::restoreBackup(fixture, error), "address mismatch backup rejected");
    require(!KeyMaterial::restoreBackup(temp.filePath(QStringLiteral("absent.txt")), error), "missing backup rejected");
    const auto descriptorFixture = temp.filePath(QStringLiteral("fixture-0-2.txt"));
    {
        QFile f(descriptorFixture);
        const auto firstHex = QByteArrayLiteral("HORIZON-RIECOIN-VANITY-1\nnetwork=ric-mainnet\naddress=").size() + 63 + 12 + 9;
        require(f.open(QIODevice::ReadWrite) && f.seek(firstHex) && f.write("1", 1) == 1, "corrupt descriptor fixture");
    }
    require(!KeyMaterial::restoreBackup(descriptorFixture, error), "private descriptor checksum corruption rejected");
    Search search;
    require(!search.start(QStringLiteral("bad"), {}, KeyType::RawTr, 1, error), "impossible search never starts");
    require(!search.snapshot().running, "invalid search no workers");
    require(search.start({}, {}, KeyType::RawTr, 2, error) && wait(search), "CSPRNG random key generation");
    auto result = search.takeResult();
    require(result && result->verifyOwnership(), "generated key ownership");
    const auto randomBackup = temp.filePath(QStringLiteral("random-discarded-test-key.txt"));
    require(result->exportBackup(randomBackup, error), "CSPRNG result exports");
    require(KeyMaterial::restoreBackup(randomBackup, error) != nullptr, "CSPRNG restore");
    if (argc == 3) {
        QProcess oracle;
        oracle.start(QString::fromLocal8Bit(argv[1]), {QStringLiteral(RIECOIN_VANITY_ORACLE), QString::fromLocal8Bit(argv[2]), randomBackup});
        require(oracle.waitForFinished(15000) && oracle.exitCode() == 0, "CSPRNG independent Core oracle");
        ++oracleCount;
    }
    require(search.start(QStringLiteral("q"), QStringLiteral("q"), KeyType::Tr, 2, error) && wait(search), "real prefix and suffix search");
    result = search.takeResult();
    require(result && result->address().startsWith(QStringLiteral("ric1pq")) && result->address().endsWith(QLatin1Char('q')), "actual match meets both constraints");
    const auto matchBackup = temp.filePath(QStringLiteral("matched-discarded-test-key.txt"));
    require(result->exportBackup(matchBackup, error) && KeyMaterial::restoreBackup(matchBackup, error) != nullptr, "matched tr result backup/restore");
    if (argc == 3) {
        QProcess oracle;
        oracle.start(QString::fromLocal8Bit(argv[1]), {QStringLiteral(RIECOIN_VANITY_ORACLE), QString::fromLocal8Bit(argv[2]), matchBackup});
        require(oracle.waitForFinished(15000) && oracle.exitCode() == 0, "matched tr independent Core oracle");
        ++oracleCount;
    }

    double rawRate = 0, trRate = 0;
    for (auto type : {KeyType::RawTr, KeyType::Tr}) {
        // Eight fixed symbols: expected 2^40. Stop after a bounded real work interval.
        require(search.start(QStringLiteral("qqqqqqqq"), {}, type, 1, error), "benchmark starts");
        require(!search.start({}, {}, type, 1, error), "double start refused");
        QThread::msleep(1200);
        QElapsedTimer cancellation; cancellation.start(); search.cancel();
        require(wait(search, 2000), "cancel bounded");
        auto snapshot = search.snapshot();
        require(snapshot.error.isEmpty() && snapshot.tested > 0 && snapshot.elapsedSeconds >= 1, "benchmark real candidates and wall time");
        require(std::abs(snapshot.addressesPerSecond * snapshot.elapsedSeconds - snapshot.tested) < 0.01, "rate matches real count/time");
        require(cancellation.elapsed() < 500, "cancellation latency under 500 ms");
        if (type == KeyType::RawTr) rawRate = snapshot.addressesPerSecond; else trRate = snapshot.addressesPerSecond;
        std::cout << "BENCH mode=" << (type == KeyType::RawTr ? "rawtr" : "tr") << " workers=1 tested=" << snapshot.tested
                  << " wall_s=" << snapshot.elapsedSeconds << " addresses_per_s=" << snapshot.addressesPerSecond
                  << " cancel_ms=" << cancellation.elapsed() << '\n';
    }
    for (int i = 0; i < 8; ++i) {
        require(search.start(QStringLiteral("qqqqqqqq"), {}, KeyType::RawTr, 2, error), "restart starts");
        search.cancel(); require(wait(search, 2000), "immediate cancel/restart");
    }
    std::cout << "RIECOIN_VANITY_CONTRACT_PASS core_oracles=" << oracleCount << " encoder_properties=4800 rawtr_over_tr=" << rawRate / trRate << '\n';
    return 0;
}
