#include "pool_workspace.h"

#include <QApplication>
#include <QCoreApplication>
#include <QComboBox>
#include <QLabel>
#include <QLineEdit>
#include <QSettings>
#include <cassert>
#include <iostream>

#undef assert
#define assert(expression) do {                                                   \
    if (!(expression)) {                                                         \
        std::cerr << "CHECK FAILED line " << __LINE__ << ": " #expression       \
                  << '\n';                                                       \
        return 100;                                                              \
    }                                                                            \
} while (false)

int main(int argc, char** argv)
{
    QApplication app(argc, argv);
    QCoreApplication::setOrganizationName(QStringLiteral("GapMiner-Horizon-Tests"));
    QCoreApplication::setApplicationName(QStringLiteral("pool-workspace-isolated"));
    QSettings().clear();
    QString error;
    HorizonPoolProfile valid{QStringLiteral("Suprnova GAP"),
                             QStringLiteral("gap.suprnova.cc"), 2433,
                             QStringLiteral("user.worker"), QStringLiteral("password"),
                             QStringLiteral("profile-id")};
    assert(PoolWorkspace::validateProfile(valid, error));
    assert(PoolWorkspace::canonicalEndpoint(valid) ==
           QStringLiteral("stratum+tcp://gap.suprnova.cc:2433"));
    HorizonPoolProfile bad = valid;
    bad.worker = QStringLiteral("user worker");
    assert(!PoolWorkspace::validateProfile(bad, error));
    bad = valid;
    bad.host = QStringLiteral("https://gap.suprnova.cc");
    assert(!PoolWorkspace::validateProfile(bad, error));
    {
        QSettings settings;
        settings.setValue(QStringLiteral("horizon/pool/profile-ids"),
                          QStringList{QStringLiteral("profile-id")});
        settings.setValue(QStringLiteral("horizon/pool/profiles/profile-id/label"),
                          QStringLiteral("Suprnova GAP"));
        settings.setValue(QStringLiteral("horizon/pool/profiles/profile-id/host"),
                          QStringLiteral("gap.suprnova.cc"));
        settings.setValue(QStringLiteral("horizon/pool/profiles/profile-id/port"), 2433);
        settings.setValue(QStringLiteral("horizon/pool/profiles/profile-id/worker"),
                          QStringLiteral("user.worker"));
    }
    PoolWorkspace workspace;
    const auto* accountPolicy = workspace.findChild<QLabel*>(QStringLiteral("poolAccountPolicy"));
    assert(accountPolicy != nullptr);
    assert(accountPolicy->text().contains(QStringLiteral("multiple workers under one account"),
                                          Qt::CaseInsensitive));
    assert(accountPolicy->text().contains(QStringLiteral("may be investigated"),
                                          Qt::CaseInsensitive));
    assert(workspace.savedProfileChoices().size() == 1);
    HorizonPoolProfile resolved;
    assert(!workspace.resolveSavedProfile(QStringLiteral("missing-profile"), resolved, error));
    assert(!workspace.resolveSavedProfile(QStringLiteral("profile-id"), resolved, error));
    auto* selector = workspace.findChild<QComboBox*>(QStringLiteral("poolProfileSelector"));
    auto* password = workspace.findChild<QLineEdit*>(QStringLiteral("poolWorkerPassword"));
    assert(selector != nullptr && password != nullptr);
    selector->setCurrentIndex(selector->findData(QStringLiteral("profile-id")));
    password->setText(QStringLiteral("session-secret"));
    assert(workspace.resolveSavedProfile(QStringLiteral("profile-id"), resolved, error));
    assert(resolved.worker == QStringLiteral("user.worker"));
    assert(resolved.password == QStringLiteral("session-secret"));
    assert(!QSettings().contains(
        QStringLiteral("horizon/pool/profiles/profile-id/password")));
    return 0;
}
