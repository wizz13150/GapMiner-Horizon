#include "archive_export_workspace.h"

#include <QApplication>
#include <QCryptographicHash>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QPushButton>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTemporaryDir>
#include <QFileInfo>
#include <QDir>

#include <cassert>
#include <iostream>

// CMake's Release configuration defines NDEBUG.  A regression test must still
// execute every check and every side-effecting fixture operation in that mode.
#undef assert
#define assert(expression) do {                                                   \
    if (!(expression)) {                                                         \
        std::cerr << "CHECK FAILED line " << __LINE__ << ": " #expression       \
                  << '\n';                                                       \
        return 100;                                                              \
    }                                                                            \
} while (false)

namespace {
QByteArray validRecord()
{
    const QString observed = QStringLiteral("2026-08-15T00:00:00.000Z");
    const QString runId = QStringLiteral("run-export-fixture");
    const QString candidate(64, QLatin1Char('a'));
    const QString material = QStringLiteral("%1|%2|%3|30|30.50|101|131")
        .arg(runId, candidate, observed);
    const QString historyId = QString::fromLatin1(QCryptographicHash::hash(
        material.toUtf8(), QCryptographicHash::Sha256).toHex());
    const QJsonObject object{
        {"schema", "gapminer-r4-exact-gap-history-v1"}, {"history_id", historyId},
        {"run_id", runId}, {"sequence", 1}, {"observed_utc", observed},
        {"verified_utc", observed}, {"domain_id", "gapcoin-0.16.3-live"},
        {"segment", "shift-512"}, {"candidate_id", candidate}, {"gap", "30"},
        {"exact_gap", "30"}, {"merit", "30.50"}, {"merit_decimal", "30.50"},
        {"epistemic_status", "EXACT_GAPCOIN_PRP"}, {"proof_state", "host_validated"},
        {"endpoint_left", "101"}, {"endpoint_right", "131"}, {"block_height", "12"},
        {"block_hash", QString(64, QLatin1Char('b'))},
        {"certificate_kind", "GAPCOIN-0.16.3-PRP-ADJACENCY"},
        {"certificate_sha256", candidate}, {"device_id", "GPU-test"},
        {"number_bits", 768}, {"compute_shift", 512}};
    return QJsonDocument(object).toJson(QJsonDocument::Compact);
}
}

int main(int argc, char** argv)
{
    QApplication app(argc, argv);
    if (argc == 4 && QString::fromLocal8Bit(argv[1]) == QLatin1String("--audit-one")) {
        QFile source(QString::fromLocal8Bit(argv[2]));
        if (!source.open(QIODevice::ReadOnly | QIODevice::Text)) return 10;
        QByteArray selectedLine;
        GapScienceRecord selected;
        while (!source.atEnd()) {
            const QByteArray line = source.readLine();
            QString parseError;
            if (ParseExactGapV1(line, &selected, &parseError)) {
                selectedLine = line.trimmed();
                selectedLine.append('\n');
                break;
            }
        }
        if (selectedLine.isEmpty()) return 11;
        QTemporaryDir isolated;
        if (!isolated.isValid()) return 12;
        const QString journalPath = isolated.filePath(QStringLiteral("one-real-record.jsonl"));
        QFile journal(journalPath);
        if (!journal.open(QIODevice::WriteOnly | QIODevice::NewOnly) ||
            journal.write(selectedLine) != selectedLine.size()) return 13;
        journal.close();
        ArchiveExportWorkspace audit;
        audit.setDiscovererInput(QStringLiteral("Horizon QA"));
        audit.setJournalPath(journalPath);
        audit.setReceiptDirectory(isolated.filePath(QStringLiteral("receipts")));
        QString exportError;
        const QString output = QString::fromLocal8Bit(argv[3]);
        if (audit.exactRecordCount() != 1 || audit.automaticBackupCount() != 1 ||
            !audit.exportSelectedCreateOnly(output, &exportError)) {
            std::cerr << exportError.toStdString() << '\n';
            return 14;
        }
        std::cout << "REAL_ONE_RECORD history_id=" << selected.id.toStdString()
                  << " merit=" << selected.merit
                  << " artifact=" << QFileInfo(output).absoluteFilePath().toStdString()
                  << '\n';
        return 0;
    }
    QString error;
    assert(HorizonDiscovererName(QString{}, &error) == QStringLiteral("gapcoin"));
    assert(HorizonDiscovererName(QStringLiteral(" Wizz "), &error) ==
           QStringLiteral("Wizz (gapcoin)"));
    assert(HorizonDiscovererName(QStringLiteral("bad(name)"), &error).isEmpty());
    assert(HorizonDiscovererName(QStringLiteral("gapcoin"), &error).isEmpty());
    ArchiveExportWorkspace workspace;
    workspace.setDiscovererInput(QStringLiteral("Alice"));
    assert(workspace.discovererName() == QStringLiteral("Alice (gapcoin)"));
    QTemporaryDir directory;
    assert(directory.isValid());
    const QString journalPath = directory.filePath(QStringLiteral("history.jsonl"));
    QFile journal(journalPath);
    assert(journal.open(QIODevice::WriteOnly));
    const QByteArray fixture = validRecord();
    assert(journal.write(fixture) == fixture.size() && journal.write("\n") == 1);
    const QByteArray crashTail("{\"schema\":\"crash-truncated");
    assert(journal.write(crashTail) == crashTail.size());
    journal.close();
    workspace.setJournalPath(journalPath);
    workspace.setReceiptDirectory(directory.filePath(QStringLiteral("receipts")));
    assert(workspace.exactRecordCount() == 1);
    assert(workspace.automaticBackupCount() == 1);
    assert(workspace.receiptIntegrityFailureCount() == 0);
    GapScienceRecord fixtureRecord;
    assert(ParseExactGapV1(fixture, &fixtureRecord, &error));
    assert(workspace.publicationStatus(fixtureRecord.id).isEmpty());
    assert(HorizonPublicationDisplayStatus({}) == QStringLiteral("NOT ELIGIBLE"));
    assert(HorizonPublicationDisplayStatus(QStringLiteral("ELIGIBLE")) == QStringLiteral("ELIGIBLE"));
    assert(HorizonPublicationDisplayStatus(QStringLiteral("BUNDLE READY")) == QStringLiteral("BUNDLE READY"));
    assert(HorizonPublicationDisplayStatus(QStringLiteral("PENDING REVIEW")) == QStringLiteral("PENDING REVIEW"));
    assert(HorizonPublicationDisplayStatus(QStringLiteral("LISTED")) == QStringLiteral("PUBLISHED"));
    assert(HorizonPublicationActionGuidance(QString{}, true).contains(QStringLiteral("NOT ELIGIBLE")));
    assert(!HorizonPublicationActionGuidance(QString{}, true).contains(QStringLiteral("NOT SUBMITTED")));
    auto* catalogue = workspace.findChild<QTableWidget*>(
        QStringLiteral("archiveCatalogueTable"));
    assert(catalogue && catalogue->rowCount() == 1 && catalogue->columnCount() == 9);
    // A weak/unqualified discovery is visibly NOT ELIGIBLE, never a network
    // submission state.  The check button also starts disabled: no row is
    // checked until the operator explicitly selects it.
    assert(catalogue->item(0, 7)->text() == QStringLiteral("NOT ELIGIBLE"));
    assert(!workspace.findChild<QPushButton*>(QStringLiteral("archiveCheckSelected"))->isEnabled());
    for (int row = 0; row < catalogue->rowCount(); ++row)
        for (int column = 0; column < catalogue->columnCount(); ++column)
            assert(!catalogue->item(row, column)->text().contains(QStringLiteral("NOT SUBMITTED")));
    assert(HorizonPublicationActionGuidance(QStringLiteral("PENDING"), true)
               .contains(QStringLiteral("does not poll automatically")));

    const QString snapshotPath = directory.filePath(QStringLiteral("allgaps.sql"));
    QFile snapshot(snapshotPath);
    assert(snapshot.open(QIODevice::WriteOnly | QIODevice::NewOnly));
    const QByteArray unrelated(
        "INSERT INTO gaps VALUES(32,1,'P','F','C','gapcoin',2026,31.0,3,'103');\n");
    assert(snapshot.write(unrelated) == unrelated.size());
    snapshot.close();
    workspace.setPrimeGapListSnapshotPath(snapshotPath);
    assert(workspace.recordPublicationStatus(
        fixtureRecord.id, QStringLiteral("PENDING REVIEW"),
        QStringLiteral("USER CONFIRMED PRIME GAP LIST REVIEW REQUEST"), &error));
    assert(workspace.pendingPublicationCount() == 1);
    auto* checkSelected = workspace.findChild<QPushButton*>(
        QStringLiteral("archiveCheckSelected"));
    auto* checkPending = workspace.findChild<QPushButton*>(
        QStringLiteral("archiveCheckAllPending"));
    assert(checkSelected && !checkSelected->isEnabled());
    assert(checkPending && checkPending->isEnabled());
    catalogue->item(0, 0)->setCheckState(Qt::Checked);
    assert(checkSelected->isEnabled());
    assert(workspace.verifyPublicationNow({fixtureRecord.id}, &error));
    assert(workspace.publicationStatus(fixtureRecord.id) == QStringLiteral("PENDING REVIEW"));
    assert(workspace.pendingPublicationCount() == 1);

    assert(snapshot.open(QIODevice::WriteOnly | QIODevice::Truncate));
    const QByteArray listed(
        "INSERT INTO gaps VALUES(30,1,'P','F','C','Alice (gapcoin)',2026,30.5,3,'101');\n");
    assert(snapshot.write(listed) == listed.size());
    snapshot.close();
    assert(workspace.verifyPublicationNow({fixtureRecord.id}, &error));
    assert(workspace.publicationStatus(fixtureRecord.id) == QStringLiteral("PUBLISHED"));
    assert(workspace.pendingPublicationCount() == 0);
    assert(!workspace.recordPublicationStatus(
        fixtureRecord.id, QStringLiteral("PENDING"),
        QStringLiteral("ILLEGAL REGRESSION"), &error));
    const QString exportPath = directory.filePath(QStringLiteral("one-record.json"));
    assert(workspace.exportSelectedCreateOnly(exportPath, &error));
    assert(!workspace.exportSelectedCreateOnly(exportPath, &error));
    QFile exported(exportPath);
    assert(exported.open(QIODevice::ReadOnly));
    const QByteArray exportedBytes = exported.readAll();
    assert(exportedBytes.contains("gapminer-horizon-evidence-bundle-v2"));
    assert(exportedBytes.contains("prime_gap_list_action"));
    assert(!exportedBytes.contains("external_submission"));
    assert(exportedBytes.contains("Alice (gapcoin)"));

    // The canonical journal is already durable when live admission is called.
    // Missing secondary-backup configuration must not make that result vanish.
    ArchiveExportWorkspace noBackupWorkspace;
    error.clear();
    assert(noBackupWorkspace.admitDurableJournalLine(fixture, &error));
    assert(noBackupWorkspace.exactRecordCount() == 1);
    assert(error.contains(QStringLiteral("AUTO BACKUP FAILED")));

    // A restart must expose tampering of the immutable automatic artifact.
    const QDir automaticDirectory(QDir(directory.filePath(QStringLiteral("receipts")))
                                      .filePath(QStringLiteral("automatic-records")));
    const QFileInfoList automaticFiles = automaticDirectory.entryInfoList(
        {QStringLiteral("*.jsonl")}, QDir::Files, QDir::Name);
    assert(automaticFiles.size() == 1);
    QFile tampered(automaticFiles.front().absoluteFilePath());
    assert(tampered.open(QIODevice::WriteOnly | QIODevice::Truncate));
    assert(tampered.write("tampered\n") == 9);
    tampered.close();
    ArchiveExportWorkspace restarted;
    restarted.setJournalPath(journalPath);
    restarted.setReceiptDirectory(directory.filePath(QStringLiteral("receipts")));
    restarted.setPrimeGapListSnapshotPath(snapshotPath);
    assert(restarted.exactRecordCount() == 1);
    assert(restarted.receiptIntegrityFailureCount() == 1);
    assert(restarted.publicationStatus(fixtureRecord.id) == QStringLiteral("PUBLISHED"));
    assert(restarted.pendingPublicationCount() == 0);
    return 0;
}
