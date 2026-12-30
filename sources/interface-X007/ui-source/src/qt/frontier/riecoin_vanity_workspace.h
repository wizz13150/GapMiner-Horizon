#pragma once

#include "riecoin_vanity.h"

#include <QWidget>
#include <future>

class QComboBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QPushButton;
class QSpinBox;
class QTimer;

class RiecoinVanityWorkspace final : public QWidget {
public:
    explicit RiecoinVanityWorkspace(QWidget* parent = nullptr);
    ~RiecoinVanityWorkspace() override;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    void validatePattern();
    void refresh();
    void start();
    void restore();
    void exportBackup();
    void showResult(std::unique_ptr<riecoin::vanity::KeyMaterial>);
    bool mayDiscard();
    void updateBackend();
    void discoverGpus();

    riecoin::vanity::Search m_search;
    std::unique_ptr<riecoin::vanity::KeyMaterial> m_result;
    QLineEdit *m_prefix{}, *m_suffix{}, *m_address{}, *m_descriptor{};
    QComboBox *m_type{}, *m_backend{};
    QListWidget* m_gpus{};
    QWidget* m_gpuControls{};
    QPushButton* m_discover{};
    QLabel *m_gpuStatus{}, *m_deviceProgress{};
    struct Discovery { std::vector<riecoin::vanity::CudaDevice> devices; QString error; };
    std::future<Discovery> m_discovery;
    bool m_discovering{false};
    QSpinBox* m_threads{};
    QPushButton *m_start{}, *m_stop{}, *m_export{}, *m_restore{}, *m_copy{}, *m_clear{};
    QLabel *m_status{}, *m_estimate{}, *m_rate{}, *m_count{}, *m_elapsed{};
    QTimer* m_timer{};
    bool m_running{false}, m_backedUp{false}, m_patternValid{false};
};
