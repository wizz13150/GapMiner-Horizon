#include "gap_science_workspace.h"

#include <QComboBox>
#include <QCryptographicHash>
#include <QDateTimeEdit>
#include <QFile>
#include <QFileDialog>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QHeaderView>
#include <QHBoxLayout>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QSet>
#include <QSplitter>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QTextStream>
#include <QVBoxLayout>

#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr auto kSchema = "gapminer-r4-exact-gap-history-v1";
const QRegularExpression kSha256(QStringLiteral("^[0-9a-f]{64}$"),
                                QRegularExpression::CaseInsensitiveOption);
const QRegularExpression kDecimalInteger(QStringLiteral("^[1-9][0-9]*$"));
const QRegularExpression kDecimalMerit(QStringLiteral("^(?:0|[1-9][0-9]*)(?:\\.[0-9]+)?$"));
const QRegularExpression kHexInteger(QStringLiteral("^(?:0[xX])?[0-9a-fA-F]+$"));

QString exactHexToDecimal(QString hexadecimal)
{
    hexadecimal = hexadecimal.trimmed();
    if (hexadecimal.startsWith(QStringLiteral("0x"), Qt::CaseInsensitive)) {
        hexadecimal.remove(0, 2);
    }
    if (hexadecimal.isEmpty() || !kHexInteger.match(hexadecimal).hasMatch()) return {};
    QString decimal(QStringLiteral("0"));
    for (const QChar digit : hexadecimal) {
        const int value = digit.isDigit()
            ? digit.digitValue()
            : 10 + digit.toLower().unicode() - QLatin1Char('a').unicode();
        int carry = value;
        for (qsizetype index = decimal.size() - 1; index >= 0; --index) {
            const int expanded = decimal.at(index).digitValue() * 16 + carry;
            decimal[index] = QChar(QLatin1Char('0').unicode() + expanded % 10);
            carry = expanded / 10;
        }
        while (carry > 0) {
            decimal.prepend(QChar(QLatin1Char('0').unicode() + carry % 10));
            carry /= 10;
        }
    }
    qsizetype first = 0;
    while (first + 1 < decimal.size() && decimal.at(first) == QLatin1Char('0')) ++first;
    return decimal.mid(first);
}

bool requiredString(const QJsonObject& o, const char* key, QString* value, QString* error)
{
    const auto v = o.value(QLatin1String(key));
    if (!v.isString() || v.toString().trimmed().isEmpty()) {
        if (error) *error = QString("missing/non-string %1").arg(QLatin1String(key));
        return false;
    }
    *value = v.toString().trimmed();
    return true;
}

bool requiredJsonInteger(const QJsonObject& o, const char* key, qint64* value, QString* error)
{
    const auto v = o.value(QLatin1String(key));
    if (!v.isDouble() || !std::isfinite(v.toDouble()) || std::floor(v.toDouble()) != v.toDouble()) {
        if (error) *error = QString("missing/non-integral %1").arg(QLatin1String(key));
        return false;
    }
    *value = static_cast<qint64>(v.toDouble());
    return true;
}

bool decimalDifferenceEquals(const QString& left, const QString& right,
                             const QString& expected)
{
    if (!kDecimalInteger.match(left).hasMatch() ||
        !kDecimalInteger.match(right).hasMatch() ||
        !kDecimalInteger.match(expected).hasMatch()) return false;
    if (right.size() < left.size() ||
        (right.size() == left.size() && right <= left)) return false;
    QString result(right.size(), QLatin1Char('0'));
    int borrow = 0;
    int li = left.size() - 1;
    for (int ri = right.size() - 1; ri >= 0; --ri, --li) {
        int digit = right.at(ri).digitValue() - borrow -
                    (li >= 0 ? left.at(li).digitValue() : 0);
        if (digit < 0) { digit += 10; borrow = 1; } else borrow = 0;
        result[ri] = QChar(QLatin1Char('0').unicode() + digit);
    }
    if (borrow != 0) return false;
    qsizetype first = 0;
    while (first + 1 < result.size() && result.at(first) == QLatin1Char('0')) ++first;
    return result.mid(first) == expected;
}

bool optionalString(const QJsonObject& object, const char* key, QString* output,
                    QString* error)
{
    const QJsonValue value = object.value(QLatin1String(key));
    if (!value.isString()) {
        if (error) *error = QStringLiteral("missing/non-string %1").arg(QLatin1String(key));
        return false;
    }
    *output = value.toString().trimmed();
    return true;
}

QString csv(QString s)
{
    s.replace('"', "\"\"");
    return '"' + s + '"';
}

QJsonObject toJson(const GapScienceRecord& r)
{
    QJsonObject o{{"schema", "gapminer-horizon-science-export-v1"}, {"history_id", r.id},
                  {"observed_utc", r.discoveredUtc.toUTC().toString(Qt::ISODateWithMs)},
                  {"endpoint_left", r.leftEndpoint}, {"endpoint_right", r.rightEndpoint},
                  {"exact_gap", QString::number(r.gap)},
                  {"merit_decimal", QString::number(r.merit, 'g', 17)},
                  {"compute_shift", r.shift}, {"proof_state", r.proofStatus},
                  {"epistemic_status", r.epistemicStatus},
                  {"certificate_kind", r.certificateKind}, {"run_id", r.runId}};
    if (r.height >= 0) o.insert("block_height", QString::number(r.height));
    if (!r.blockHash.isEmpty()) o.insert("block_hash", r.blockHash);
    if (!r.device.isEmpty()) o.insert("device_id", r.device);
    if (!r.recoveryNote.isEmpty()) o.insert("recovery_note", r.recoveryNote);
    return o;
}

bool allowedStatus(const QString& s)
{
    static const QSet<QString> statuses{
        "observed_local", "host_validated", "submitted", "node_accepted",
        "canonical_confirmed", "rejected", "orphaned", "unknown"};
    return statuses.contains(s);
}
} // namespace

bool ParseExactGapV1(const QByteArray& line, GapScienceRecord* out, QString* error)
{
    if (!out) { if (error) *error = "null output"; return false; }
    QJsonParseError parse;
    const auto document = QJsonDocument::fromJson(line, &parse);
    if (parse.error != QJsonParseError::NoError || !document.isObject()) {
        if (error) *error = "invalid JSON object";
        return false;
    }
    const QJsonObject o = document.object();
    if (o.value("schema").toString() != QLatin1String(kSchema)) {
        if (error) *error = "schema must be gapminer-r4-exact-gap-history-v1";
        return false;
    }
    GapScienceRecord r;
    QString candidateId;
    QString gapText;
    QString exactGapText;
    QString meritText;
    QString meritDecimal;
    QString verifiedUtcText;
    QString certificateSha256;
    if (!requiredString(o, "history_id", &r.id, error) ||
        !requiredString(o, "run_id", &r.runId, error) ||
        !requiredString(o, "candidate_id", &candidateId, error) ||
        !requiredString(o, "endpoint_left", &r.leftEndpoint, error) ||
        !requiredString(o, "endpoint_right", &r.rightEndpoint, error) ||
        !requiredString(o, "gap", &gapText, error) ||
        !requiredString(o, "exact_gap", &exactGapText, error) ||
        !requiredString(o, "merit", &meritText, error) ||
        !requiredString(o, "merit_decimal", &meritDecimal, error) ||
        !requiredString(o, "epistemic_status", &r.epistemicStatus, error) ||
        !requiredString(o, "proof_state", &r.proofStatus, error) ||
        !requiredString(o, "certificate_kind", &r.certificateKind, error) ||
        !optionalString(o, "certificate_sha256", &certificateSha256, error) ||
        !requiredString(o, "device_id", &r.device, error) ||
        !requiredString(o, "verified_utc", &verifiedUtcText, error)) return false;
    const QString identityLeft = r.leftEndpoint;
    const QString identityRight = r.rightEndpoint;
    const bool legacyUiRegression =
        r.proofStatus == QLatin1String("EXACT GAPCOIN PRP") &&
        r.epistemicStatus == QLatin1String("LIVE DISCOVERY") &&
        certificateSha256.isEmpty() &&
        r.certificateKind == QLatin1String("GAPCOIN-0.16.3-PRP-ADJACENCY") &&
        kHexInteger.match(identityLeft).hasMatch() &&
        kHexInteger.match(identityRight).hasMatch();
    const QString observedUtcText = o.value("observed_utc").toString();
    const auto date = QDateTime::fromString(observedUtcText, Qt::ISODateWithMs);
    const auto verified = QDateTime::fromString(verifiedUtcText, Qt::ISODateWithMs);
    if (!date.isValid() || !verified.isValid() || !observedUtcText.endsWith(QLatin1Char('Z')) ||
        !verifiedUtcText.endsWith(QLatin1Char('Z')) || verified < date) {
        if (error) *error = "invalid UTC observation/verification timestamps";
        return false;
    }
    r.discoveredUtc = date.toUTC();
    if (!kSha256.match(r.id).hasMatch() || !kSha256.match(candidateId).hasMatch() ||
        (!legacyUiRegression && !kSha256.match(certificateSha256).hasMatch())) {
        if (error) *error = "invalid SHA-256 identity";
        return false;
    }
    if (gapText != exactGapText || !kDecimalInteger.match(exactGapText).hasMatch()) {
        if (error) *error = "gap/exact_gap mismatch or non-canonical decimal";
        return false;
    }
    if (legacyUiRegression) {
        r.leftEndpoint = exactHexToDecimal(identityLeft);
        r.rightEndpoint = exactHexToDecimal(identityRight);
        if (r.leftEndpoint.isEmpty() || r.rightEndpoint.isEmpty()) {
            if (error) *error = "legacy endpoint recovery failed";
            return false;
        }
        r.proofStatus = QStringLiteral("host_validated");
        r.epistemicStatus = QStringLiteral("EXACT_GAPCOIN_PRP");
        r.recoveryNote = QStringLiteral(
            "RECOVERED_V1_UI_SERIALIZATION · ORIGINAL HISTORY PRESERVED");
    }
    bool gapOk = false;
    r.gap = exactGapText.toLongLong(&gapOk);
    if (!gapOk || r.gap <= 0 || !decimalDifferenceEquals(
            r.leftEndpoint, r.rightEndpoint, exactGapText)) {
        if (error) *error = "endpoint difference does not equal exact_gap";
        return false;
    }
    qint64 shift = 0;
    if (!requiredJsonInteger(o, "compute_shift", &shift, error) ||
        shift < 0 || shift > 16384) {
        if (error && error->isEmpty()) *error = "shift outside 0..16384";
        return false;
    }
    r.shift = static_cast<int>(shift);
    bool meritOk = false;
    r.merit = meritDecimal.toDouble(&meritOk);
    if (meritText != meritDecimal || !kDecimalMerit.match(meritDecimal).hasMatch() ||
        !meritOk || !std::isfinite(r.merit) || r.merit <= 0.0) {
        if (error) *error = "merit/merit_decimal mismatch or invalid decimal";
        return false;
    }
    if (!allowedStatus(r.proofStatus)) { if (error) *error = "unrecognized proof_status"; return false; }
    if (r.epistemicStatus != QLatin1String("EXACT_GAPCOIN_PRP")) {
        if (error) *error = "record is not an exact Gapcoin PRP adjacency";
        return false;
    }
    QString heightText;
    if (!optionalString(o, "block_height", &heightText, error)) return false;
    if (!heightText.isEmpty()) {
        bool heightOk = false;
        r.height = heightText.toLongLong(&heightOk);
        if (!heightOk || r.height < 0 || QString::number(r.height) != heightText) {
            if (error) *error = "invalid block_height";
            return false;
        }
    }
    if (!optionalString(o, "block_hash", &r.blockHash, error)) return false;
    if (!r.blockHash.isEmpty() && !kSha256.match(r.blockHash).hasMatch()) {
        if (error) *error = "invalid block_hash";
        return false;
    }
    const QString material = QStringLiteral("%1|%2|%3|%4|%5|%6|%7")
        .arg(r.runId, candidateId, observedUtcText, exactGapText, meritDecimal,
             identityLeft, identityRight);
    const QString computedId = QString::fromLatin1(QCryptographicHash::hash(
        material.toUtf8(), QCryptographicHash::Sha256).toHex());
    if (computedId.compare(r.id, Qt::CaseInsensitive) != 0) {
        if (error) *error = "history_id does not bind the record";
        return false;
    }
    *out = std::move(r);
    return true;
}

QVector<GapScienceRecord> FilterGapScienceRecords(const QVector<GapScienceRecord>& records,
                                                    const GapScienceFilter& filter)
{
    QVector<GapScienceRecord> result;
    for (const auto& r : records) {
        if (r.merit < filter.minimumMerit || (filter.shift >= 0 && r.shift != filter.shift) ||
            (!filter.proofStatus.isEmpty() && r.proofStatus != filter.proofStatus) ||
            (filter.fromUtc.isValid() && r.discoveredUtc < filter.fromUtc.toUTC()) ||
            (filter.toUtc.isValid() && r.discoveredUtc > filter.toUtc.toUTC())) continue;
        result.push_back(r);
    }
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        return a.merit == b.merit ? a.id < b.id : a.merit > b.merit;
    });
    return result;
}

bool ExportGapScienceSelectionCreateOnly(const QString& path, const QVector<GapScienceRecord>& records,
                                         bool jsonLines, QString* error)
{
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text | QIODevice::NewOnly)) {
        if (error) *error = "refusing export: target exists or cannot be created";
        return false;
    }
    QTextStream stream(&file);
    if (jsonLines) {
        for (const auto& r : records) stream << QJsonDocument(toJson(r)).toJson(QJsonDocument::Compact);
    } else {
        stream << "history_id,observed_utc,endpoint_left,endpoint_right,exact_gap,merit_decimal,compute_shift,proof_state,epistemic_status,certificate_kind,block_height,block_hash,device_id,run_id,recovery_note\n";
        for (const auto& r : records) stream << csv(r.id) << ',' << csv(r.discoveredUtc.toUTC().toString(Qt::ISODateWithMs))
            << ',' << csv(r.leftEndpoint) << ',' << csv(r.rightEndpoint) << ',' << r.gap << ','
            << QString::number(r.merit, 'g', 17) << ',' << r.shift << ',' << csv(r.proofStatus) << ','
            << csv(r.epistemicStatus) << ',' << csv(r.certificateKind) << ','
            << (r.height < 0 ? QString{} : QString::number(r.height)) << ','
            << csv(r.blockHash) << ',' << csv(r.device) << ',' << csv(r.runId) << ','
            << csv(r.recoveryNote) << '\n';
    }
    if (stream.status() != QTextStream::Ok) { if (error) *error = "write failure"; return false; }
    return true;
}

GapScienceWorkspace::GapScienceWorkspace(QWidget* parent) : QWidget(parent)
{
    setObjectName(QStringLiteral("gapScienceWorkspace"));
    setAttribute(Qt::WA_StyledBackground, true);
    buildUi();
}

void GapScienceWorkspace::buildUi()
{
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(26, 20, 26, 22);
    root->setSpacing(12);

    auto* hero = new QFrame(this);
    hero->setObjectName(QStringLiteral("scienceHero"));
    auto* heroLayout = new QVBoxLayout(hero);
    heroLayout->setContentsMargins(20, 15, 20, 15);
    heroLayout->setSpacing(3);
    auto* eyebrow = new QLabel(QStringLiteral("PRIME-GAP OBSERVATORY · p  ─────  Δ  ─────  q"), hero);
    eyebrow->setObjectName(QStringLiteral("scienceEyebrow"));
    auto* title = new QLabel(QStringLiteral("GAP SCIENCE"), hero);
    title->setObjectName(QStringLiteral("scienceTitle"));
    auto* subtitle = new QLabel(QStringLiteral(
        "Explore exact durable discoveries, their merit and their proof trail. "
        "This view never polls the wallet and never competes with mining."), hero);
    subtitle->setObjectName(QStringLiteral("scienceSubtitle"));
    subtitle->setWordWrap(true);
    heroLayout->addWidget(eyebrow);
    heroLayout->addWidget(title);
    heroLayout->addWidget(subtitle);
    root->addWidget(hero);

    auto* metrics = new QHBoxLayout;
    metrics->setSpacing(10);
    m_visibleCount = new QLabel(this);
    m_bestMerit = new QLabel(this);
    m_validationCount = new QLabel(this);
    for (QLabel* metric : {m_visibleCount, m_bestMerit, m_validationCount}) {
        metric->setObjectName(QStringLiteral("scienceMetric"));
        metric->setAlignment(Qt::AlignCenter);
        metrics->addWidget(metric, 1);
    }
    root->addLayout(metrics);

    auto* filterCard = new QFrame(this);
    filterCard->setObjectName(QStringLiteral("scienceCard"));
    auto* filterLayout = new QGridLayout(filterCard);
    filterLayout->setContentsMargins(16, 11, 16, 13);
    filterLayout->setHorizontalSpacing(10);
    filterLayout->setVerticalSpacing(5);
    auto* filterTitle = new QLabel(QStringLiteral("FOCUS LENS · FILTER WITHOUT ALTERING THE ARCHIVE"), filterCard);
    filterTitle->setObjectName(QStringLiteral("scienceCardTitle"));
    filterLayout->addWidget(filterTitle, 0, 0, 1, 5);
    m_merit = new QLineEdit("0", filterCard); m_merit->setPlaceholderText("minimum merit");
    m_shift = new QComboBox(filterCard); m_shift->addItem("All shifts", -1);
    m_status = new QComboBox(filterCard); m_status->addItem("All proof states", "");
    for (const auto& s : {"observed_local", "host_validated", "submitted", "node_accepted", "canonical_confirmed", "rejected", "orphaned", "unknown"}) m_status->addItem(s, s);
    m_from = new QDateTimeEdit(filterCard); m_to = new QDateTimeEdit(filterCard);
    for (auto* edit : {m_from, m_to}) {
        edit->setDisplayFormat("yyyy-MM-dd HH:mm UTC"); edit->setTimeZone(QTimeZone::UTC);
        edit->setSpecialValueText("Any time");
    }
    m_from->setDateTime(m_from->minimumDateTime());
    m_to->setDateTime(m_to->maximumDateTime());
    const std::array<std::pair<const char*, QWidget*>, 5> filters{{
        {"MINIMUM MERIT", m_merit}, {"SHIFT", m_shift}, {"PROOF", m_status},
        {"FROM", m_from}, {"TO", m_to}
    }};
    for (int column = 0; column < static_cast<int>(filters.size()); ++column) {
        auto* label = new QLabel(QString::fromLatin1(filters.at(column).first), filterCard);
        label->setObjectName(QStringLiteral("scienceField"));
        filterLayout->addWidget(label, 1, column);
        filterLayout->addWidget(filters.at(column).second, 2, column);
    }
    root->addWidget(filterCard);

    auto* evidence = new QSplitter(Qt::Horizontal, this);
    evidence->setChildrenCollapsible(false);
    auto* catalogueCard = new QFrame(evidence);
    catalogueCard->setObjectName(QStringLiteral("scienceCard"));
    auto* catalogueLayout = new QVBoxLayout(catalogueCard);
    catalogueLayout->setContentsMargins(12, 11, 12, 12);
    auto* catalogueTitle = new QLabel(QStringLiteral("DISCOVERY CONSTELLATION"), catalogueCard);
    catalogueTitle->setObjectName(QStringLiteral("scienceCardTitle"));
    catalogueLayout->addWidget(catalogueTitle);
    m_table = new QTableWidget(catalogueCard); m_table->setColumnCount(8);
    m_table->setHorizontalHeaderLabels({"Merit", "Gap", "Shift", "Proof", "Certificate", "UTC", "Height", "History ID"});
    m_table->setSelectionBehavior(QAbstractItemView::SelectRows); m_table->setSelectionMode(QAbstractItemView::ExtendedSelection);
    m_table->setEditTriggers(QAbstractItemView::NoEditTriggers); m_table->setSortingEnabled(true);
    m_table->horizontalHeader()->setStretchLastSection(true);
    m_table->verticalHeader()->hide();
    m_table->setAlternatingRowColors(true);
    catalogueLayout->addWidget(m_table, 1);

    auto* proofCard = new QFrame(evidence);
    proofCard->setObjectName(QStringLiteral("scienceCard"));
    auto* proofLayout = new QVBoxLayout(proofCard);
    proofLayout->setContentsMargins(14, 11, 14, 12);
    auto* proofTitle = new QLabel(QStringLiteral("EVIDENCE CAPSULE"), proofCard);
    proofTitle->setObjectName(QStringLiteral("scienceCardTitle"));
    m_detail = new QPlainTextEdit(proofCard);
    m_detail->setReadOnly(true);
    m_detail->setPlaceholderText(QStringLiteral(
        "Select a discovery to inspect p, q, Δ, merit and its durable proof identity."));
    proofLayout->addWidget(proofTitle);
    proofLayout->addWidget(m_detail, 1);
    m_exportCsv = new QPushButton("CSV", proofCard);
    m_exportJson = new QPushButton("JSONL", proofCard);
    m_exportCsv->setToolTip(QStringLiteral("Create a new CSV from the selected exact records; existing files are never overwritten."));
    m_exportJson->setToolTip(QStringLiteral("Create a new JSONL from the selected exact records; existing files are never overwritten."));
    auto* exports = new QHBoxLayout;
    exports->addWidget(new QLabel(QStringLiteral("CREATE-ONLY SELECTION"), proofCard));
    exports->addStretch();
    exports->addWidget(m_exportCsv);
    exports->addWidget(m_exportJson);
    proofLayout->addLayout(exports);
    evidence->addWidget(catalogueCard);
    evidence->addWidget(proofCard);
    evidence->setStretchFactor(0, 3);
    evidence->setStretchFactor(1, 2);
    root->addWidget(evidence, 1);
    m_summary = new QLabel("NO SCIENTIFIC JOURNAL LOADED · READ-ONLY", this);
    m_summary->setObjectName(QStringLiteral("scienceSummary"));
    root->addWidget(m_summary);
    const auto refresh = [this] { rebuildTable(); };
    connect(m_merit, &QLineEdit::textChanged, this, refresh); connect(m_shift, qOverload<int>(&QComboBox::currentIndexChanged), this, refresh);
    connect(m_status, qOverload<int>(&QComboBox::currentIndexChanged), this, refresh); connect(m_from, &QDateTimeEdit::dateTimeChanged, this, refresh); connect(m_to, &QDateTimeEdit::dateTimeChanged, this, refresh);
    connect(m_table, &QTableWidget::itemSelectionChanged, this, [this] { showSelectedDetail(); });
    connect(m_exportCsv, &QPushButton::clicked, this, [this] { exportSelection(false); }); connect(m_exportJson, &QPushButton::clicked, this, [this] { exportSelection(true); });
    setStyleSheet(QStringLiteral(
        "QWidget#gapScienceWorkspace{background:#02131a;color:#d9fffa;}"
        "QFrame#scienceHero{background:#031820;border:1px solid #16515c;border-radius:14px;}"
        "QLabel#scienceEyebrow{color:#48c8ed;font:600 9px monospace;}"
        "QLabel#scienceTitle{color:#69efc5;font:700 22px monospace;}"
        "QLabel#scienceSubtitle{color:#83b9c4;font:9px monospace;}"
        "QLabel#scienceMetric{background:#062832;border:1px solid #24606d;border-radius:10px;"
        "padding:9px;color:#dffff8;font:700 10px monospace;}"
        "QFrame#scienceCard{background:#041b23;border:1px solid #174b56;border-radius:14px;}"
        "QLabel#scienceCardTitle{color:#ffad4a;font:700 10px monospace;}"
        "QLabel#scienceField{color:#69aebb;font:600 8px monospace;}"
        "QLabel#scienceSummary{color:#72b9c6;font:8px monospace;padding:2px;}"
        "QLineEdit,QComboBox,QDateTimeEdit{background:#03131a;color:#e8fffb;border:1px solid #286672;"
        "border-radius:8px;padding:7px;}"
        "QPlainTextEdit{background:#020f15;color:#c6f7ef;border:1px solid #174b56;"
        "border-radius:8px;padding:9px;font:9px monospace;}"
        "QTableWidget{background:#03151c;alternate-background-color:#05212a;color:#dffff8;"
        "border:0;gridline-color:#123a44;selection-background-color:#0d4948;}"
        "QHeaderView::section{background:#082c34;color:#69efc5;border:0;"
        "border-right:1px solid #245e69;padding:7px;font:700 8px monospace;}"
        "QPushButton{background:#0b3838;color:#69efc5;border:1px solid #69efc5;"
        "border-radius:9px;padding:7px 13px;font:700 8px monospace;}"
        "QSplitter::handle{background:#0d3640;width:3px;}"));
}

GapScienceLoadReport GapScienceWorkspace::loadJournalReadOnly(const QString& journalPath)
{
    GapScienceLoadReport report; m_records.clear(); QFile journal(journalPath);
    if (!journal.open(QIODevice::ReadOnly | QIODevice::Text)) { report.errors << "journal cannot be opened read-only"; rebuildTable(); return report; }
    QSet<QString> ids;
    while (!journal.atEnd()) { const QByteArray line = journal.readLine(); ++report.lines; if (line.trimmed().isEmpty()) continue;
        GapScienceRecord record; QString failure;
        if (!ParseExactGapV1(line, &record, &failure)) { ++report.rejected; report.errors << QString("line %1: %2").arg(report.lines).arg(failure); continue; }
        if (ids.contains(record.id)) { ++report.duplicates; continue; }
        ids.insert(record.id); m_records.push_back(std::move(record)); ++report.accepted;
    }
    rebuildShiftChoices();
    rebuildTable();
    return report;
}

bool GapScienceWorkspace::admitDurableJournalLine(const QByteArray& line, QString* error)
{
    GapScienceRecord record;
    if (!ParseExactGapV1(line, &record, error)) return false;

    const auto duplicate = std::find_if(
        m_records.cbegin(), m_records.cend(), [&record](const GapScienceRecord& existing) {
            return existing.id.compare(record.id, Qt::CaseInsensitive) == 0;
        });
    if (duplicate != m_records.cend()) return true;

    m_records.push_back(std::move(record));
    rebuildShiftChoices();
    rebuildTable();
    return true;
}

void GapScienceWorkspace::rebuildShiftChoices()
{
    QSet<int> shifts;
    for (const auto& record : m_records) shifts.insert(record.shift);
    const QVariant selected = m_shift->currentData();
    m_shift->blockSignals(true);
    m_shift->clear();
    m_shift->addItem("All shifts", -1);
    auto ordered = shifts.values();
    std::sort(ordered.begin(), ordered.end());
    for (int shift : ordered) m_shift->addItem(QString::number(shift), shift);
    const int index = m_shift->findData(selected);
    m_shift->setCurrentIndex(index >= 0 ? index : 0);
    m_shift->blockSignals(false);
}

GapScienceFilter GapScienceWorkspace::activeFilter() const
{
    GapScienceFilter f; bool ok = false; const double merit = m_merit->text().toDouble(&ok); f.minimumMerit = ok && merit >= 0.0 ? merit : 0.0;
    f.shift = m_shift->currentData().toInt(); f.proofStatus = m_status->currentData().toString();
    if (m_from->dateTime() > m_from->minimumDateTime()) f.fromUtc = m_from->dateTime();
    if (m_to->dateTime() < m_to->maximumDateTime()) f.toUtc = m_to->dateTime();
    return f;
}

QVector<GapScienceRecord> GapScienceWorkspace::visibleRecords() const { return FilterGapScienceRecords(m_records, activeFilter()); }

void GapScienceWorkspace::updateSummary(const QVector<GapScienceRecord>& visible)
{
    int validated = 0; int recovered = 0; double best = 0.0; qint64 gap = 0;
    for (const auto& r : visible) { if (r.proofStatus == QLatin1String("host_validated")) ++validated; if (!r.recoveryNote.isEmpty()) ++recovered; if (r.merit > best) { best = r.merit; gap = r.gap; } }
    m_visibleCount->setText(QStringLiteral("VISIBLE EXACT GAPS\n%1").arg(visible.size()));
    m_bestMerit->setText(best > 0.0
        ? QStringLiteral("BEST OBSERVED\nM%1 · Δ%2").arg(best, 0, 'f', 6).arg(gap)
        : QStringLiteral("BEST OBSERVED\n—"));
    m_validationCount->setText(QStringLiteral("HOST-VALIDATED\n%1").arg(validated));
    m_summary->setText(QString("READ-ONLY SCIENCE INDEX · %1 EXACT · %2 HOST-VALIDATED · %3 RECOVERED V1")
        .arg(visible.size()).arg(validated).arg(recovered));
}

void GapScienceWorkspace::rebuildTable()
{
    const auto visible = visibleRecords(); m_table->setSortingEnabled(false); m_table->setRowCount(visible.size());
    for (int row = 0; row < visible.size(); ++row) { const auto& r = visible[row]; const QStringList cells{
        QString::number(r.merit, 'f', 9), QString::number(r.gap), QString::number(r.shift),
        r.recoveryNote.isEmpty() ? r.proofStatus : r.proofStatus + QStringLiteral(" · RECOVERED V1"),
        r.certificateKind, r.discoveredUtc.toString(Qt::ISODate), r.height < 0 ? "—" : QString::number(r.height), r.id};
        for (int col = 0; col < cells.size(); ++col) { auto* item = new QTableWidgetItem(cells[col]); item->setData(Qt::UserRole, r.id); m_table->setItem(row, col, item); }
    }
    m_table->setSortingEnabled(true); updateSummary(visible); m_detail->clear();
}

void GapScienceWorkspace::showSelectedDetail()
{
    const auto items = m_table->selectedItems(); if (items.isEmpty()) return; const QString id = items.first()->data(Qt::UserRole).toString();
    for (const auto& r : m_records) if (r.id == id) { m_detail->setPlainText(QString("EXACT GAP %1\n\nUTC: %2\nHEIGHT: %3\nSHIFT: %4\nGAP Δ: %5\nMERIT: M%6\nPROOF: %7\nEPISTEMIC STATUS: %8\nCERTIFICATE: %9\nRECOVERY: %10\nRUN: %11\n\nLEFT PRIME p (%12 digits)\n%13\n\nRIGHT PRIME q (%14 digits)\n%15\n\nBLOCK: %16\nDEVICE: %17")
        .arg(r.id, r.discoveredUtc.toString(Qt::ISODate), r.height < 0 ? "unknown" : QString::number(r.height), QString::number(r.shift), QString::number(r.gap), QString::number(r.merit, 'f', 12), r.proofStatus, r.epistemicStatus, r.certificateKind, r.recoveryNote.isEmpty() ? QStringLiteral("NONE") : r.recoveryNote, r.runId, QString::number(r.leftEndpoint.size()), r.leftEndpoint, QString::number(r.rightEndpoint.size()), r.rightEndpoint, r.blockHash, r.device)); return; }
}

void GapScienceWorkspace::exportSelection(bool jsonLines)
{
    QSet<QString> ids; for (const auto* item : m_table->selectedItems()) ids.insert(item->data(Qt::UserRole).toString());
    QVector<GapScienceRecord> picked; for (const auto& r : visibleRecords()) if (ids.contains(r.id)) picked.push_back(r);
    if (picked.isEmpty()) { QMessageBox::information(this, "Gap Science Explorer", "Select one or more results first."); return; }
    const QString extension = jsonLines ? "jsonl" : "csv"; const QString path = QFileDialog::getSaveFileName(this, "Create new scientific export", {}, "* ." + extension);
    if (path.isEmpty()) return; QString error; if (!ExportGapScienceSelectionCreateOnly(path, picked, jsonLines, &error)) QMessageBox::warning(this, "Export refused", error);
}
