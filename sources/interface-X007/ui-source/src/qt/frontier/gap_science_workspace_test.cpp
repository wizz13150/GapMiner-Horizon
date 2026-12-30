#include "gap_science_workspace.h"

#include <QApplication>
#include <QCryptographicHash>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QTemporaryDir>

#include <cstdlib>
#include <iostream>

namespace {
void require(bool value, const char* message)
{
    if (!value) { std::cerr << message << '\n'; std::exit(1); }
}

QByteArray valid(const QString& tag, double merit = 30.5, int shift = 512)
{
    const QString observed = QStringLiteral("2026-08-15T00:00:00.000Z");
    const QString runId = QStringLiteral("run-") + tag;
    const QString candidate = QString(64, tag.isEmpty() ? QLatin1Char('a') : tag.front().toLower());
    const QString left = QStringLiteral("101");
    const QString right = QStringLiteral("131");
    const QString gap = QStringLiteral("30");
    const QString meritText = QString::number(merit, 'f', 2);
    const QString material = QStringLiteral("%1|%2|%3|%4|%5|%6|%7")
        .arg(runId, candidate, observed, gap, meritText, left, right);
    const QString historyId = QString::fromLatin1(QCryptographicHash::hash(
        material.toUtf8(), QCryptographicHash::Sha256).toHex());
    QJsonObject object{
        {"schema", "gapminer-r4-exact-gap-history-v1"}, {"history_id", historyId},
        {"run_id", runId}, {"sequence", 1}, {"observed_utc", observed},
        {"verified_utc", observed}, {"domain_id", "gapcoin-0.16.3-live"},
        {"segment", QStringLiteral("shift-%1").arg(shift)}, {"candidate_id", candidate},
        {"gap", gap}, {"exact_gap", gap}, {"merit", meritText},
        {"merit_decimal", meritText}, {"epistemic_status", "EXACT_GAPCOIN_PRP"},
        {"proof_state", "host_validated"}, {"endpoint_left", left},
        {"endpoint_right", right}, {"block_height", "12"},
        {"block_hash", QString(64, QLatin1Char('b'))},
        {"certificate_kind", "GAPCOIN-0.16.3-PRP-ADJACENCY"},
        {"certificate_sha256", candidate}, {"device_id", "GPU-test"},
        {"number_bits", 768}, {"compute_shift", shift}};
    return QJsonDocument(object).toJson(QJsonDocument::Compact);
}

QByteArray recoverableLegacyUiRecord()
{
    const QString observed = QStringLiteral("2026-08-15T01:02:03.000Z");
    const QString runId = QStringLiteral("run-legacy-ui-regression");
    const QString candidate(64, QLatin1Char('9'));
    // These are hexadecimal endpoint strings from the affected UI builds:
    // 0x65 = 101 and 0x83 = 131, hence the exact gap is 30.
    const QString leftHex = QStringLiteral("65");
    const QString rightHex = QStringLiteral("83");
    const QString gap = QStringLiteral("30");
    const QString merit = QStringLiteral("31.31");
    const QString material = QStringLiteral("%1|%2|%3|%4|%5|%6|%7")
        .arg(runId, candidate, observed, gap, merit, leftHex, rightHex);
    const QString historyId = QString::fromLatin1(QCryptographicHash::hash(
        material.toUtf8(), QCryptographicHash::Sha256).toHex());
    const QJsonObject object{
        {"schema", "gapminer-r4-exact-gap-history-v1"}, {"history_id", historyId},
        {"run_id", runId}, {"sequence", 11}, {"observed_utc", observed},
        {"verified_utc", observed}, {"domain_id", "gapcoin-0163-live"},
        {"segment", "shift-512"}, {"candidate_id", candidate}, {"gap", gap},
        {"exact_gap", gap}, {"merit", merit}, {"merit_decimal", merit},
        {"epistemic_status", "LIVE DISCOVERY"},
        {"proof_state", "EXACT GAPCOIN PRP"}, {"endpoint_left", leftHex},
        {"endpoint_right", rightHex}, {"block_height", ""}, {"block_hash", ""},
        {"certificate_kind", "GAPCOIN-0.16.3-PRP-ADJACENCY"},
        {"certificate_sha256", ""}, {"device_id", "GPU-legacy"},
        {"number_bits", 768}, {"compute_shift", 512}};
    return QJsonDocument(object).toJson(QJsonDocument::Compact);
}
}

int main(int argc, char** argv)
{
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QApplication app(argc, argv);
    GapScienceRecord record;
    QString error;
    require(ParseExactGapV1(valid("a"), &record, &error), "valid durable history rejected");
    require(record.proofStatus == "host_validated" && record.shift == 512 &&
            record.gap == 30 && record.leftEndpoint == "101" &&
            record.rightEndpoint == "131", "valid fields not preserved");
    require(!ParseExactGapV1("{", &record, &error), "broken JSON accepted");
    QByteArray wrongEndpoint = valid("c").replace("\"endpoint_right\":\"131\"",
                                                   "\"endpoint_right\":\"132\"");
    require(!ParseExactGapV1(wrongEndpoint, &record, &error),
            "endpoint/gap arithmetic mismatch accepted");
    QByteArray wrongIdentity = valid("d").replace("\"exact_gap\":\"30\"",
                                                   "\"exact_gap\":\"31\"");
    require(!ParseExactGapV1(wrongIdentity, &record, &error),
            "mutated hash-bound record accepted");
    require(ParseExactGapV1(recoverableLegacyUiRecord(), &record, &error),
            "known append-only UI serialization regression was not recovered");
    require(record.leftEndpoint == "101" && record.rightEndpoint == "131" &&
            record.gap == 30 && record.proofStatus == "host_validated" &&
            record.epistemicStatus == "EXACT_GAPCOIN_PRP" &&
            !record.recoveryNote.isEmpty(),
            "legacy recovery did not produce a transparent canonical record");
    QByteArray hostileLegacy = recoverableLegacyUiRecord();
    hostileLegacy.replace("\"endpoint_right\":\"83\"", "\"endpoint_right\":\"84\"");
    require(!ParseExactGapV1(hostileLegacy, &record, &error),
            "mutated legacy endpoint was accepted after recovery");

    QVector<GapScienceRecord> input;
    ParseExactGapV1(valid("e", 20.0, 281), &record, &error); input.push_back(record);
    ParseExactGapV1(valid("f", 32.0, 512), &record, &error); input.push_back(record);
    GapScienceFilter filter; filter.minimumMerit = 25.0; filter.shift = 512;
    const auto filtered = FilterGapScienceRecords(input, filter);
    require(filtered.size() == 1 && filtered.first().merit == 32.0,
            "filter/sort failure");

    QTemporaryDir dir;
    require(dir.isValid(), "temporary dir failure");
    const QString path = dir.filePath("selection.jsonl");
    require(ExportGapScienceSelectionCreateOnly(path, filtered, true, &error),
            "create-only export failed");
    require(!ExportGapScienceSelectionCreateOnly(path, filtered, true, &error),
            "existing export overwritten");
    QFile exported(path);
    require(exported.open(QIODevice::ReadOnly), "export unreadable");
    require(exported.readAll().contains("gapminer-horizon-science-export-v1"),
            "export content wrong");

    const QString journalPath = dir.filePath("exact-gaps-v1.jsonl");
    QFile journal(journalPath);
    require(journal.open(QIODevice::WriteOnly | QIODevice::Text),
            "journal create failure");
    journal.write(valid("a")); journal.write("\n");
    journal.write(valid("a")); journal.write("\n");
    journal.write("not-json\n"); journal.close();
    GapScienceWorkspace workspace;
    const GapScienceLoadReport report = workspace.loadJournalReadOnly(journalPath);
    require(report.accepted == 1 && report.duplicates == 1 && report.rejected == 1 &&
            workspace.records().size() == 1, "hostile journal dedup failure");

    const QByteArray fresh = valid("f", 33.0, 1024);
    require(journal.open(QIODevice::Append | QIODevice::Text),
            "journal reopen for live append failure");
    require(journal.write(fresh) == fresh.size() && journal.write("\n") == 1 &&
            journal.flush(), "durable live append failure");
    journal.close();
    require(workspace.admitDurableJournalLine(fresh, &error),
            "fresh durable line was not admitted live");
    require(workspace.records().size() == 2,
            "Gap Science did not update after a fresh durable gap");
    require(workspace.admitDurableJournalLine(fresh, &error) &&
            workspace.records().size() == 2,
            "live admission is not idempotent");
    require(!workspace.admitDurableJournalLine("not-json", &error) &&
            workspace.records().size() == 2,
            "malformed live line changed the catalogue");

    if (argc == 3 && QString::fromLocal8Bit(argv[1]) == QLatin1String("--audit-journal")) {
        GapScienceWorkspace auditWorkspace;
        const GapScienceLoadReport audit = auditWorkspace.loadJournalReadOnly(
            QString::fromLocal8Bit(argv[2]));
        std::cout << "AUDIT lines=" << audit.lines
                  << " accepted=" << audit.accepted
                  << " duplicates=" << audit.duplicates
                  << " rejected=" << audit.rejected
                  << " records=" << auditWorkspace.records().size() << '\n';
        if (audit.lines <= 0 || audit.rejected != 0 || audit.duplicates != 0 ||
            audit.accepted != audit.lines || auditWorkspace.records().size() != audit.accepted) {
            for (const QString& auditError : audit.errors) {
                std::cerr << auditError.toStdString() << '\n';
            }
            return 2;
        }
    }
    return 0;
}
