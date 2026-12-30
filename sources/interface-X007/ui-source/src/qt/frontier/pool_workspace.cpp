#include "pool_workspace.h"
#include "horizon_workspace_style.h"

#include <QComboBox>
#include <QApplication>
#include <QClipboard>
#include <QDesktopServices>
#include <QFormLayout>
#include <QFrame>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QSettings>
#include <QSizePolicy>
#include <QSpinBox>
#include <QUuid>
#include <QVBoxLayout>
#include <QUrl>

#include <algorithm>

namespace {
QFrame* card(const QString& title, QWidget* parent, QVBoxLayout*& body)
{
    auto* frame = new QFrame(parent);
    frame->setObjectName(QStringLiteral("poolCard"));
    body = new QVBoxLayout(frame);
    body->setContentsMargins(18, 15, 18, 17);
    body->setSpacing(10);
    auto* heading = new QLabel(title, frame);
    heading->setObjectName(QStringLiteral("poolCardTitle"));
    heading->setSizePolicy(QSizePolicy::Preferred, QSizePolicy::Fixed);
    heading->setAlignment(Qt::AlignLeft | Qt::AlignVCenter);
    body->addWidget(heading);
    return frame;
}
}

PoolWorkspace::PoolWorkspace(QWidget* parent) : QWidget(parent)
{
    setObjectName(QStringLiteral("poolWorkspace"));
    setAttribute(Qt::WA_StyledBackground, true);
    auto* root = new QVBoxLayout(this);
    root->setContentsMargins(30, 24, 30, 24);
    root->setSpacing(14);
    auto* eyebrow = new QLabel(QStringLiteral("GAPCOIN STRATUM · SHARED SEARCH ORBIT"), this);
    eyebrow->setObjectName(QStringLiteral("poolEyebrow"));
    auto* title = new QLabel(QStringLiteral("POOL / SUPRNOVA"), this);
    title->setObjectName(QStringLiteral("poolTitle"));
    auto* subtitle = new QLabel(
        QStringLiteral("Route one mining resource into the shared prime-gap search without changing other lanes."), this);
    subtitle->setObjectName(QStringLiteral("poolSubtitle"));
    root->addWidget(eyebrow);
    root->addWidget(title);
    root->addWidget(subtitle);

    auto* row = new QHBoxLayout;
    row->setSpacing(14);
    QVBoxLayout* connectionBody{};
    auto* connectionCard = card(QStringLiteral("01 · CONNECTION VECTOR"), this, connectionBody);
    auto* form = new QFormLayout;
    m_host = new QLineEdit(QStringLiteral("gap.suprnova.cc"), connectionCard);
    m_port = new QSpinBox(connectionCard);
    m_port->setRange(1, 65535);
    m_port->setValue(2433);
    form->addRow(QStringLiteral("HOST"), m_host);
    form->addRow(QStringLiteral("PORT"), m_port);
    connectionBody->addLayout(form);
    auto* endpoint = new QLabel(
        QStringLiteral("NEW STRATUM · stratum+tcp://gap.suprnova.cc:2433\nLEGACY FALLBACK · port 2434"), connectionCard);
    endpoint->setObjectName(QStringLiteral("poolHint"));
    connectionBody->addWidget(endpoint);
    auto* connectionActions = new QHBoxLayout;
    auto* openPool = new QPushButton(QStringLiteral("OPEN SUPRNOVA"), connectionCard);
    auto* createAccount = new QPushButton(QStringLiteral("CREATE ACCOUNT"), connectionCard);
    auto* copyEndpoint = new QPushButton(QStringLiteral("COPY SUPRNOVA URL"), connectionCard);
    openPool->setToolTip(QStringLiteral("Open the official GAP pool page in the default browser."));
    copyEndpoint->setToolTip(QStringLiteral(
        "Copy https://gap.suprnova.cc/ without copying credentials or worker data."));
    createAccount->setToolTip(QStringLiteral("Open the official Suprnova GAP account registration page."));
    connectionActions->addWidget(openPool);
    connectionActions->addWidget(createAccount);
    connectionActions->addWidget(copyEndpoint);
    connectionActions->addStretch(1);
    connectionBody->addLayout(connectionActions);
    connect(openPool, &QPushButton::clicked, this, [] {
        QDesktopServices::openUrl(QUrl(QStringLiteral("https://gap.suprnova.cc/")));
    });
    connect(createAccount, &QPushButton::clicked, this, [] {
        QDesktopServices::openUrl(QUrl(
            QStringLiteral("https://gap.suprnova.cc/index.php?page=register")));
    });
    connect(copyEndpoint, &QPushButton::clicked, this, [this] {
        QApplication::clipboard()->setText(QStringLiteral("https://gap.suprnova.cc/"));
        m_detail = QStringLiteral("SUPRNOVA PUBLIC URL COPIED · NO CREDENTIAL INCLUDED");
        refresh();
    });
    // The identity card is taller.  Absorb the remaining row height here so
    // labels and fields stay top-aligned instead of being vertically spread.
    connectionBody->addStretch(1);

    QVBoxLayout* identityBody{};
    auto* identityCard = card(QStringLiteral("02 · WORKER IDENTITY"), this, identityBody);
    auto* profileRow = new QHBoxLayout;
    m_profile = new QComboBox(identityCard);
    auto* newProfile = new QPushButton(QStringLiteral("NEW"), identityCard);
    auto* saveProfile = new QPushButton(QStringLiteral("SAVE PROFILE"), identityCard);
    auto* deleteProfile = new QPushButton(QStringLiteral("DELETE"), identityCard);
    m_profile->setObjectName(QStringLiteral("poolProfileSelector"));
    newProfile->setObjectName(QStringLiteral("poolProfileNew"));
    saveProfile->setObjectName(QStringLiteral("poolProfileSave"));
    deleteProfile->setObjectName(QStringLiteral("poolProfileDelete"));
    newProfile->setToolTip(QStringLiteral("Start an unsaved account/worker profile."));
    saveProfile->setToolTip(QStringLiteral("Save the label, endpoint and worker login. Passwords are never persisted."));
    deleteProfile->setToolTip(QStringLiteral("Delete only this local profile; the Suprnova account is untouched."));
    profileRow->addWidget(m_profile, 1);
    profileRow->addWidget(newProfile);
    profileRow->addWidget(saveProfile);
    profileRow->addWidget(deleteProfile);
    identityBody->addLayout(profileRow);
    auto* identity = new QFormLayout;
    m_profileLabel = new QLineEdit(identityCard);
    m_profileLabel->setObjectName(QStringLiteral("poolProfileLabel"));
    m_profileLabel->setPlaceholderText(QStringLiteral("e.g. Main account · RTX 3090"));
    m_worker = new QLineEdit(identityCard);
    m_worker->setObjectName(QStringLiteral("poolWorkerLogin"));
    m_worker->setPlaceholderText(QStringLiteral("account.worker"));
    m_password = new QLineEdit(identityCard);
    m_password->setObjectName(QStringLiteral("poolWorkerPassword"));
    m_password->setEchoMode(QLineEdit::Password);
    m_password->setPlaceholderText(QStringLiteral("worker password · memory only"));
    identity->addRow(QStringLiteral("PROFILE NAME"), m_profileLabel);
    identity->addRow(QStringLiteral("WORKER LOGIN"), m_worker);
    identity->addRow(QStringLiteral("PASSWORD"), m_password);
    identityBody->addLayout(identity);
    auto* privacy = new QLabel(
        QStringLiteral("Credentials are never written to logs, exports or benchmark receipts."), identityCard);
    privacy->setObjectName(QStringLiteral("poolHint"));
    privacy->setWordWrap(true);
    identityBody->addWidget(privacy);
    auto* accountPolicy = new QLabel(QStringLiteral(
        "Multiple local profiles are supported. Suprnova currently recommends multiple workers under one account; "
        "its terms warn that multiple accounts controlled by one person may be investigated."), identityCard);
    accountPolicy->setObjectName(QStringLiteral("poolAccountPolicy"));
    accountPolicy->setWordWrap(true);
    identityBody->addWidget(accountPolicy);
    auto* workerActions = new QHBoxLayout;
    auto* manageWorkersDirect = new QPushButton(
        QStringLiteral("CREATE / EDIT / DELETE WORKERS"), identityCard);
    manageWorkersDirect->setToolTip(QStringLiteral(
        "Open Suprnova's authenticated worker manager. Horizon does not scrape private forms or CSRF tokens."));
    workerActions->addWidget(manageWorkersDirect);
    workerActions->addStretch(1);
    identityBody->addLayout(workerActions);
    connect(manageWorkersDirect, &QPushButton::clicked, this, [] {
        QDesktopServices::openUrl(QUrl(
            QStringLiteral("https://gap.suprnova.cc/index.php?page=account&action=workers")));
    });
    row->addWidget(connectionCard, 1, Qt::AlignTop);
    row->addWidget(identityCard, 1, Qt::AlignTop);
    root->addLayout(row);
    m_status = new QLabel(QStringLiteral(
        "SAVE WORKER PROFILES HERE · ASSIGN RESOURCES IN CONFIG · START / STOP ONLY FROM MINING CARDS"), this);
    m_status->setObjectName(QStringLiteral("poolWorkflow"));
    m_status->setWordWrap(true);
    root->addWidget(m_status);
    root->addStretch(1);

    setStyleSheet(HorizonWorkspaceControlStyle() + QStringLiteral(
        "QWidget#poolWorkspace{background:#02131a;color:#e8fffb;}"
        "QLabel#poolEyebrow{color:#46c8ee;font:600 9px monospace;}"
        "QLabel#poolTitle{color:#69efc5;font:700 22px monospace;}"
        "QLabel#poolSubtitle,QLabel#poolHint,QLabel#poolAccountPolicy{color:#83b9c4;font:9px monospace;}"
        "QFrame#poolCard{background:#041b23;border:1px solid #174b56;border-radius:14px;}"
        "QLabel#poolCardTitle{color:#ffad4a;font:700 10px monospace;}"
        "QLabel#poolWorkflow{background:#062832;border:1px solid #24606d;border-radius:10px;"
        "padding:11px;color:#9fe9dd;font:700 9px monospace;}"
        "QLabel#poolState{background:#062832;border:1px solid #24606d;border-radius:9px;"
        "padding:9px;color:#9fe9dd;font:700 9px monospace;}"
        "QFormLayout QLabel{color:#9bd8cf;font:600 9px monospace;}"));

    connect(m_profile, &QComboBox::currentIndexChanged, this,
            [this](int) { applySelectedProfile(); });
    connect(m_password, &QLineEdit::textChanged, this, [this](const QString& value) {
        const QString id = m_profile->currentData().toString();
        if (!id.isEmpty()) m_sessionPasswords.insert(id, value);
    });
    connect(newProfile, &QPushButton::clicked, this, [this] { resetEditor(); });
    connect(saveProfile, &QPushButton::clicked, this, [this] { saveCurrentProfile(); });
    connect(deleteProfile, &QPushButton::clicked, this, [this] { deleteCurrentProfile(); });
    loadProfiles();

    refresh();
}

bool PoolWorkspace::validateProfile(const HorizonPoolProfile& profile, QString& error)
{
    static const QRegularExpression host(QStringLiteral("^[A-Za-z0-9.-]{1,253}$"));
    static const QRegularExpression worker(QStringLiteral("^[^\\s/:]{1,128}$"));
    if (!host.match(profile.host.trimmed()).hasMatch() || profile.port < 1 ||
        profile.port > 65535 || !worker.match(profile.worker.trimmed()).hasMatch() ||
        profile.password.size() > 256) {
        error = QStringLiteral("INVALID POOL HOST, PORT OR WORKER IDENTITY");
        return false;
    }
    return true;
}

QString PoolWorkspace::canonicalEndpoint(const HorizonPoolProfile& profile)
{
    return QStringLiteral("stratum+tcp://%1:%2")
        .arg(profile.host.trimmed().toLower()).arg(profile.port);
}

void PoolWorkspace::setProfilesChangedCallback(ProfilesChangedCallback callback)
{
    m_profilesChanged = std::move(callback);
}

QVector<QPair<QString, QString>> PoolWorkspace::savedProfileChoices() const
{
    QVector<QPair<QString, QString>> choices;
    choices.reserve(m_savedProfiles.size());
    for (const HorizonPoolProfile& profile : m_savedProfiles) {
        choices.append({profile.profileId, profile.label});
    }
    return choices;
}

bool PoolWorkspace::resolveSavedProfile(const QString& profileId,
                                        HorizonPoolProfile& profile,
                                        QString& error) const
{
    for (const HorizonPoolProfile& saved : m_savedProfiles) {
        if (saved.profileId != profileId) continue;
        profile = saved;
        profile.password = m_sessionPasswords.value(profileId);
        if (profile.password.isEmpty()) {
            error = QStringLiteral(
                "ENTER THIS POOL PROFILE'S PASSWORD IN POOL BEFORE SWITCHING THE CARD ON");
            return false;
        }
        if (!validateProfile(profile, error)) return false;
        return true;
    }
    error = QStringLiteral("THE ASSIGNED POOL PROFILE NO LONGER EXISTS");
    return false;
}

HorizonPoolProfile PoolWorkspace::currentProfile() const
{
    return {m_profileLabel->text().trimmed(), m_host->text().trimmed(),
            m_port->value(), m_worker->text().trimmed(), m_password->text(),
            m_profile->currentData().toString()};
}

void PoolWorkspace::loadProfiles()
{
    m_savedProfiles.clear();
    QSettings settings;
    const QStringList ids = settings.value(QStringLiteral("horizon/pool/profile-ids")).toStringList();
    for (const QString& id : ids) {
        if (id.isEmpty()) continue;
        const QString base = QStringLiteral("horizon/pool/profiles/%1/").arg(id);
        HorizonPoolProfile profile;
        profile.profileId = id;
        profile.label = settings.value(base + QStringLiteral("label")).toString().trimmed();
        profile.host = settings.value(base + QStringLiteral("host"),
                                      QStringLiteral("gap.suprnova.cc")).toString().trimmed();
        profile.port = settings.value(base + QStringLiteral("port"), 2433).toInt();
        profile.worker = settings.value(base + QStringLiteral("worker")).toString().trimmed();
        if (profile.label.isEmpty() || profile.worker.isEmpty()) continue;
        m_savedProfiles.append(std::move(profile));
    }
    m_profile->blockSignals(true);
    m_profile->clear();
    m_profile->addItem(QStringLiteral("TEMPORARY / UNSAVED"), QString{});
    for (const HorizonPoolProfile& profile : m_savedProfiles) {
        m_profile->addItem(profile.label, profile.profileId);
    }
    m_profile->blockSignals(false);
    resetEditor();
}

void PoolWorkspace::persistProfiles() const
{
    QSettings settings;
    settings.remove(QStringLiteral("horizon/pool/profiles"));
    QStringList ids;
    for (const HorizonPoolProfile& profile : m_savedProfiles) {
        ids.append(profile.profileId);
        const QString base = QStringLiteral("horizon/pool/profiles/%1/").arg(profile.profileId);
        settings.setValue(base + QStringLiteral("label"), profile.label);
        settings.setValue(base + QStringLiteral("host"), profile.host);
        settings.setValue(base + QStringLiteral("port"), profile.port);
        settings.setValue(base + QStringLiteral("worker"), profile.worker);
    }
    settings.setValue(QStringLiteral("horizon/pool/profile-ids"), ids);
    settings.sync();
}

void PoolWorkspace::applySelectedProfile()
{
    const QString id = m_profile->currentData().toString();
    if (id.isEmpty()) return;
    for (const HorizonPoolProfile& profile : m_savedProfiles) {
        if (profile.profileId != id) continue;
        m_profileLabel->setText(profile.label);
        m_host->setText(profile.host);
        m_port->setValue(profile.port);
        m_worker->setText(profile.worker);
        m_password->setText(m_sessionPasswords.value(id));
        m_detail = m_password->text().isEmpty()
            ? QStringLiteral("PROFILE LOADED · ENTER PASSWORD FOR THIS SESSION")
            : QStringLiteral("PROFILE LOADED · SESSION PASSWORD READY");
        refresh();
        return;
    }
}

void PoolWorkspace::saveCurrentProfile()
{
    HorizonPoolProfile profile = currentProfile();
    const QString sessionPassword = profile.password;
    QString error;
    if (profile.label.isEmpty() || profile.label.size() > 80 ||
        !validateProfile(profile, error)) {
        m_detail = profile.label.isEmpty() ? QStringLiteral("PROFILE NAME IS REQUIRED") : error;
        refresh();
        return;
    }
    QString id = m_profile->currentData().toString();
    if (id.isEmpty()) id = QUuid::createUuid().toString(QUuid::WithoutBraces);
    profile.profileId = id;
    m_sessionPasswords.insert(id, sessionPassword);
    profile.password.clear();
    bool replaced = false;
    for (HorizonPoolProfile& saved : m_savedProfiles) {
        if (saved.profileId == id) { saved = profile; replaced = true; break; }
    }
    if (!replaced) m_savedProfiles.append(profile);
    persistProfiles();
    loadProfiles();
    const int index = m_profile->findData(id);
    if (index >= 0) m_profile->setCurrentIndex(index);
    m_password->setText(sessionPassword);
    m_detail = QStringLiteral("PROFILE SAVED · PASSWORD REMAINS MEMORY-ONLY");
    if (m_profilesChanged) m_profilesChanged();
    refresh();
}

void PoolWorkspace::deleteCurrentProfile()
{
    const QString id = m_profile->currentData().toString();
    if (id.isEmpty()) {
        m_detail = QStringLiteral("NO SAVED PROFILE SELECTED");
        refresh();
        return;
    }
    m_savedProfiles.erase(std::remove_if(m_savedProfiles.begin(), m_savedProfiles.end(),
        [&id](const HorizonPoolProfile& profile) { return profile.profileId == id; }),
        m_savedProfiles.end());
    m_sessionPasswords.remove(id);
    persistProfiles();
    loadProfiles();
    m_detail = QStringLiteral("LOCAL PROFILE DELETED · SUPRNOVA ACCOUNT UNCHANGED");
    if (m_profilesChanged) m_profilesChanged();
    refresh();
}

void PoolWorkspace::resetEditor()
{
    if (!m_profile) return;
    m_profile->blockSignals(true);
    m_profile->setCurrentIndex(0);
    m_profile->blockSignals(false);
    m_profileLabel->clear();
    m_host->setText(QStringLiteral("gap.suprnova.cc"));
    m_port->setValue(2433);
    m_worker->clear();
    m_password->clear();
    m_detail = QStringLiteral("TEMPORARY PROFILE · NOTHING PERSISTED");
    refresh();
}

void PoolWorkspace::refresh()
{
    m_status->setText(m_detail.isEmpty()
        ? QStringLiteral("SAVE WORKER PROFILES HERE · ASSIGN RESOURCES IN CONFIG · START / STOP ONLY FROM MINING CARDS")
        : m_detail + QStringLiteral(" · START / STOP REMAINS ON THE MINING CARD"));
}
