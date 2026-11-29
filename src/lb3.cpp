#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <string>
#include <Eigen/Dense>

using namespace std;
using namespace Eigen;

const double PI = 3.14159265358979323846;

double normalize_angle(double angle) {
    while (angle > 180.0) angle -= 360.0;
    while (angle <= -180.0) angle += 360.0;
    return angle;
}

Vector3d normalize_euler(Vector3d phi) {
    double a = phi(0) * 180.0 / PI;
    double b = phi(1) * 180.0 / PI;
    double g = phi(2) * 180.0 / PI;

    a = normalize_angle(a);
    b = normalize_angle(b);
    g = normalize_angle(g);

    if (b > 90.0) {
        b = 180.0 - b;
        a = normalize_angle(a + 180.0);
        g = normalize_angle(g + 180.0);
    } else if (b < -90.0) {
        b = -180.0 - b;
        a = normalize_angle(a + 180.0);
        g = normalize_angle(g + 180.0);
    }
    return Vector3d(a * PI / 180.0, b * PI / 180.0, g * PI / 180.0);
}

struct DataPoint {
    Vector3d a, b;
};

vector<DataPoint> readData(const string& filename) {
    vector<DataPoint> data;
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: cannot open file " << filename << endl;
        exit(1);
    }
    DataPoint dp;
    while (file >> dp.a(0) >> dp.a(1) >> dp.a(2)
                >> dp.b(0) >> dp.b(1) >> dp.b(2)) {
        data.push_back(dp);
    }
    return data;
}

Matrix3d Rx(double angle) {
    Matrix3d R;
    double c = cos(angle), s = sin(angle);
    R << 1, 0, 0,
         0, c, -s,
         0, s,  c;
    return R;
}

Matrix3d Ry(double angle) {
    Matrix3d R;
    double c = cos(angle), s = sin(angle);
    R << c, 0, s,
         0, 1, 0,
        -s, 0, c;
    return R;
}

Matrix3d Rz(double angle) {
    Matrix3d R;
    double c = cos(angle), s = sin(angle);
    R << c, -s, 0,
         s,  c, 0,
         0,  0, 1;
    return R;
}

Matrix3d Wx() { Matrix3d W; W << 0, 0, 0,  0, 0, -1,  0, 1, 0; return W; }
Matrix3d Wy() { Matrix3d W; W << 0, 0, 1,  0, 0, 0,  -1, 0, 0; return W; }
Matrix3d Wz() { Matrix3d W; W << 0, -1, 0,  1, 0, 0,  0, 0, 0; return W; }

Matrix3d getR(double alpha, double beta, double gamma) {
    return Rz(gamma) * Rx(beta) * Ry(alpha);
}

VectorXd getResiduals(const vector<DataPoint>& data,
                      double alpha, double beta, double gamma) {
    int N = data.size();
    VectorXd e(3 * N);
    Matrix3d R = getR(alpha, beta, gamma);
    for (int i = 0; i < N; ++i) {
        e.segment<3>(3 * i) = R * data[i].a - data[i].b;
    }
    return e;
}

MatrixXd getJacobian(const vector<DataPoint>& data,
                     double alpha, double beta, double gamma) {
    int N = data.size();
    MatrixXd J(3 * N, 3);

    Matrix3d Rz_ = Rz(gamma);
    Matrix3d Rx_ = Rx(beta);
    Matrix3d Ry_ = Ry(alpha);

    Matrix3d M_alpha = Rz_ * Rx_ * Ry_ * Wy();
    Matrix3d M_beta  = Rz_ * Rx_ * Wx() * Ry_;
    Matrix3d M_gamma = Rz_ * Wz() * Rx_ * Ry_;

    for (int i = 0; i < N; ++i) {
        J.block<3, 1>(3 * i, 0) = M_alpha * data[i].a;
        J.block<3, 1>(3 * i, 1) = M_beta  * data[i].a;
        J.block<3, 1>(3 * i, 2) = M_gamma * data[i].a;
    }
    return J;
}

double conditionNumber(const MatrixXd& M) {
    JacobiSVD<MatrixXd> svd(M);
    VectorXd sv = svd.singularValues();
    if (sv(sv.size() - 1) < 1e-15) return 1e15;
    return sv(0) / sv(sv.size() - 1);
}

void checkJacobian(const vector<DataPoint>& data,
                   double a, double b, double g,
                   const string& tag) {
    double h = 1e-6;
    MatrixXd J_an = getJacobian(data, a, b, g);
    VectorXd e0   = getResiduals(data, a, b, g);

    cout << " Jacobian check " << tag
         << " at phi = (" << a << ", " << b << ", " << g << ") [rad] "
         << endl;

    for (int k = 0; k < 3; ++k) {
        Vector3d phi(a, b, g);
        phi(k) += h;
        VectorXd e1 = getResiduals(data, phi(0), phi(1), phi(2));
        VectorXd col_num = (e1 - e0) / h;

        double max_diff = (J_an.col(k) - col_num).cwiseAbs().maxCoeff();
        double max_an   = J_an.col(k).cwiseAbs().maxCoeff();
        double rel      = (max_an > 1e-15) ? max_diff / max_an : max_diff;

        cout << scientific << setprecision(3)
             << "  col " << k
             << "  max|analytic - numeric| = " << max_diff
             << "  (relative " << rel << ")"
             << defaultfloat << endl;
    }
    cout << endl;
}

void printGimbalLockColumns(const vector<DataPoint>& data) {
    auto printAt = [&](double a, double b, double g,
                       const string& tag, int nrows) {
        MatrixXd J = getJacobian(data, a, b, g);
        VectorXd c0 = J.col(0);
        VectorXd c1 = J.col(1);
        VectorXd c2 = J.col(2);

        cout << " " << tag
             << " : phi = (" << a << ", " << b << ", " << g << ") [rad] "
             << endl;
        cout << scientific << setprecision(6);
        for (int i = 0; i < nrows && i < c0.size(); ++i) {
            cout << "  i = " << setw(2) << i
                 << "   col0(alpha) = " << setw(13) << c0(i)
                 << "   col1(beta)  = " << setw(13) << c1(i)
                 << "   col2(gamma) = " << setw(13) << c2(i)
                 << endl;
        }
        cout << defaultfloat;

        cout << "  max|col0 - col1| = " << (c0 - c1).cwiseAbs().maxCoeff() << endl;
        cout << "  max|col0 - col2| = " << (c0 - c2).cwiseAbs().maxCoeff() << endl;
        cout << "  max|col1 - col2| = " << (c1 - c2).cwiseAbs().maxCoeff() << endl;
    };

    cout << "Columns of Jacobian: Set B" << endl;

    printAt(0.0, 0.0, 0.0, "Normal point", 6);
    printAt(0.0, 90.0 * PI / 180.0, 0.0, "Gimbal lock", 6);

    MatrixXd J_g = getJacobian(data, 0.0, 90.0 * PI / 180.0, 0.0);
    Matrix3d JTJ_g = J_g.transpose() * J_g;
    cout << "  cond(J^T J) in gimbal lock = "
         << conditionNumber(JTJ_g) << endl;
    cout << endl;
}

Vector3d gaussNewton(const vector<DataPoint>& data, Vector3d phi, const string& name) {
    cout << "Gauss-Newton Method (Set " << name << ")" << endl;
    int maxIter = 50;

    for (int iter = 0; iter < maxIter; ++iter) {
        VectorXd e = getResiduals(data, phi(0), phi(1), phi(2));
        MatrixXd J   = getJacobian(data, phi(0), phi(1), phi(2));
        Matrix3d JTJ = J.transpose() * J;
        Vector3d JTe = J.transpose() * e;

        cout << "Iteration " << setw(2) << iter
             << ": ||e|| = " << e.norm()
             << "   cond(J^T J) = " << conditionNumber(JTJ) << endl;

        Vector3d delta = JTJ.ldlt().solve(-JTe);
        phi += delta;

        if (delta.norm() < 1e-7) {
            cout << "Converged at iteration " << iter + 1 << endl;
            break;
        }
    }
    return phi;
}

Vector3d levenbergMarquardt(const vector<DataPoint>& data, Vector3d phi, const string& name) {
    cout << "Levenberg-Marquardt Method (Set " << name << ")" << endl;
    double lambda = 1e-3;
    int maxIter = 50;

    VectorXd e = getResiduals(data, phi(0), phi(1), phi(2));
    double current_norm = e.norm();

    for (int iter = 0; iter < maxIter; ++iter) {
        MatrixXd J   = getJacobian(data, phi(0), phi(1), phi(2));
        Matrix3d JTJ = J.transpose() * J;
        Vector3d JTe = J.transpose() * e;

        cout << "Iteration " << setw(2) << iter
             << ": ||e|| = " << current_norm
             << "   cond(J^T J) = " << conditionNumber(JTJ)
             << "   lambda = " << lambda << endl;

        if (JTe.norm() < 1e-8) {
            cout << "Converged (gradient small) at iteration " << iter + 1 << endl;
            break;
        }

        bool step_accepted = false;
        double prev_norm   = current_norm;
        double step_norm   = 0.0;

        while (!step_accepted) {
            Matrix3d JTJ_lambda = JTJ + lambda * Matrix3d::Identity();
            Vector3d delta = JTJ_lambda.ldlt().solve(-JTe);

            Vector3d new_phi = phi + delta;
            VectorXd new_e   = getResiduals(data, new_phi(0), new_phi(1), new_phi(2));
            double new_norm  = new_e.norm();

            if (new_norm < current_norm) {
                phi          = new_phi;
                e            = new_e;
                current_norm = new_norm;
                lambda      /= 3.0;
                step_norm    = delta.norm();
                step_accepted = true;
            } else {
                lambda *= 5.0;
                if (lambda > 1e10) {
                    cout << "Stop: lambda too large" << endl;
                    return phi;
                }
            }
        }

        if (step_norm < 1e-10 ||
            abs(prev_norm - current_norm) < 1e-9 * max(1.0, current_norm)) {
            cout << "Converged (small change) at iteration " << iter + 1 << endl;
            break;
        }
    }
    return phi;
}

void printFinalResults(const vector<DataPoint>& data, Vector3d phi, const string& name) {
    Matrix3d R = getR(phi(0), phi(1), phi(2));
    double sum_sq = 0;
    for (const auto& dp : data) {
        sum_sq += (R * dp.a - dp.b).squaredNorm();
    }
    double rms = sqrt(sum_sq / (3.0 * data.size()));

    cout << "Result (norm deg): " << (phi.transpose() * 180.0 / PI) << endl;
    cout << "RMS: " << rms << endl;
    cout << "R (" << name << ") =" << endl;
    cout << fixed << setprecision(6);
    for (int i = 0; i < 3; ++i) {
        cout << "  [ ";
        for (int j = 0; j < 3; ++j) {
            cout << setw(11) << R(i, j) << " ";
        }
        cout << "]" << endl;
    }
    cout << defaultfloat << endl;
}

int main() {
    vector<DataPoint> dataA = readData("A.txt");
    vector<DataPoint> dataB = readData("B.txt");

    if (dataA.empty() || dataB.empty()) {
        cerr << "Error: check files A.txt and B.txt" << endl;
        return 1;
    }

    Vector3d phi0_A(0.0, 0.0, 0.0);
    Vector3d phi0_B(0.0, 90.0 * PI / 180.0, 0.0);

    cout << " Jacobian numerical check " << endl << endl;
    checkJacobian(dataA, 0.0, 0.0, 0.0, "Set A, start");
    checkJacobian(dataB, 0.0, 90.0 * PI / 180.0, 0.0, "Set B, gimbal lock");

    printGimbalLockColumns(dataB);

    cout << " SET A " << endl;
    Vector3d resA_gn = gaussNewton(dataA, phi0_A, "A");
    Vector3d normA_gn = normalize_euler(resA_gn);
    printFinalResults(dataA, normA_gn, "A (GN)");

    Vector3d resA_lm = levenbergMarquardt(dataA, phi0_A, "A");
    Vector3d normA_lm = normalize_euler(resA_lm);
    printFinalResults(dataA, normA_lm, "A (LM)");

    cout << " SET B " << endl;
    Vector3d resB_gn = gaussNewton(dataB, phi0_B, "B");
    Vector3d normB_gn = normalize_euler(resB_gn);
    printFinalResults(dataB, normB_gn, "B (GN)");

    Vector3d resB_lm = levenbergMarquardt(dataB, phi0_B, "B");
    Vector3d normB_lm = normalize_euler(resB_lm);
    printFinalResults(dataB, normB_lm, "B (LM)");

    return 0;
}
