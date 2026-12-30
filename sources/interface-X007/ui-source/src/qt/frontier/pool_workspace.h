#pragma once

#include <QString>
#include <QHash>
#include <QPair>
#include <QVector>
#include <QWidget>

#include <functional>

struct HorizonPoolProfile {
    QString label;
    QString host{QStringLiteral("gap.suprnova.cc")};
    int port{2433};
    QString worker;
    QString password;
    QString profileId;
};

class PoolWorkspace final : public QWidget
{
public:
    using ProfilesChangedCallback = std::function<void()>;

    explicit PoolWorkspace(QWidget* parent = nullptr);

    static bool validateProfile(const HorizonPoolProfile& profile, QString& error);
    static QString canonicalEndpoint(const HorizonPoolProfile& profile);

    void setProfilesChangedCallback(ProfilesChangedCallback callback);
    QVector<QPair<QString, QString>> savedProfileChoices() const;
    bool resolveSavedProfile(const QString& profileId,
                             HorizonPoolProfile& profile,
                             QString& error) const;

private:
    HorizonPoolProfile currentProfile() const;
    void loadProfiles();
    void persistProfiles() const;
    void applySelectedProfile();
    void saveCurrentProfile();
    void deleteCurrentProfile();
    void resetEditor();
    void refresh();

    ProfilesChangedCallback m_profilesChanged;
    QVector<HorizonPoolProfile> m_savedProfiles;
    // Session secrets are deliberately separated from QSettings.  Keeping
    // one value per profile lets independent resource cards start different
    // workers without persisting or cross-wiring credentials.
    QHash<QString, QString> m_sessionPasswords;
    QString m_detail;
    class QComboBox* m_profile{};
    class QLineEdit* m_profileLabel{};
    class QLineEdit* m_host{};
    class QSpinBox* m_port{};
    class QLineEdit* m_worker{};
    class QLineEdit* m_password{};
    class QLabel* m_status{};
};
