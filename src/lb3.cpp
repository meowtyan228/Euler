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

double normalize_beta(double angle) {
    angle = normalize_angle(angle);
    if (angle > 90.0) angle -= 180.0;
    if (angle < -90.0) angle += 180.0;
    return angle;
}

struct DataPoint {
    Vector3d a, b;
};

vector<DataPoint> readData(const string& filename) {
    vector<DataPoint> data;
    ifstream file(filename);
    if(!file.is_open()) {
        cerr << "Error: cannot open file " << filename << endl;
        exit(1);
    }
    DataPoint dp;
    while(file >> dp.a(0) >> dp.a(1) >> dp.a(2) >> dp.b(0) >> dp.b(1) >> dp.b(2)) {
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

Matrix3d Wx() {
    Matrix3d W;
    W << 0, 0, 0,
         0, 0, -1,
         0, 1, 0;
    return W;
}

Matrix3d Wy() {
    Matrix3d W;
    W << 0, 0, 1,
         0, 0, 0,
        -1, 0, 0;
    return W;
}

Matrix3d Wz() {
    Matrix3d W;
    W << 0, -1, 0,
         1,  0, 0,
         0,  0, 0;
    return W;
}

Matrix3d getR(double alpha, double beta, double gamma) {
    return Rz(gamma) * Rx(beta) * Ry(alpha);
}

VectorXd getResiduals(const vector<DataPoint>& data, double alpha, double beta, double gamma) {
    int N = data.size();
    VectorXd e(3 * N);
    Matrix3d R = getR(alpha, beta, gamma);
    for(int i = 0; i < N; ++i) {
        Vector3d Ra = R * data[i].a;
        e.segment<3>(3 * i) = Ra - data[i].b;
    }
    return e;
}

MatrixXd getJacobian(const vector<DataPoint>& data, double alpha, double beta, double gamma) {
    int N = data.size();
    MatrixXd J(3 * N, 3);
    
    Matrix3d Rz_ = Rz(gamma);
    Matrix3d Rx_ = Rx(beta);
    Matrix3d Ry_ = Ry(alpha);
    
    Matrix3d M_alpha = Rz_ * Rx_ * Ry_ * Wy();
    Matrix3d M_beta  = Rz_ * Rx_ * Wx() * Ry_;
    Matrix3d M_gamma = Rz_ * Wz() * Rx_ * Ry_;

    for(int i = 0; i < N; ++i) {
        J.block<3, 1>(3 * i, 0) = M_alpha * data[i].a;
        J.block<3, 1>(3 * i, 1) = M_beta  * data[i].a;
        J.block<3, 1>(3 * i, 2) = M_gamma * data[i].a;
    }
    return J;
}

double conditionNumber(const MatrixXd& M) {
    JacobiSVD<MatrixXd> svd(M);
    VectorXd singularValues = svd.singularValues();
    if (singularValues(singularValues.size()-1) < 1e-15) return 1e15;
    return singularValues(0) / singularValues(singularValues.size()-1);
}

void gaussNewton(const vector<DataPoint>& data, Vector3d phi, const string& name) {
    cout << "\nGauss-Newton Method (Set " << name << ")" << endl;
    int maxIter = 50;
    
    for(int iter = 0; iter < maxIter; ++iter) {
        VectorXd e = getResiduals(data, phi(0), phi(1), phi(2));
        double norm_e = e.norm();
        
        cout << "Iteration " << iter << ": ||e|| = " << norm_e;
        
        MatrixXd J = getJacobian(data, phi(0), phi(1), phi(2));
        Matrix3d JTJ = J.transpose() * J;
        Vector3d JTe = J.transpose() * e;
        
        if (iter == 0) {
            cout << " (Condition number of J^T*J: " << conditionNumber(JTJ) << ")";
        }
        cout << endl;

        Vector3d delta = JTJ.ldlt().solve(-JTe); 
        
        phi += delta;
        
        if (delta.norm() < 1e-7) {
            cout << "Converged at iteration " << iter + 1 << endl;
            break;
        }
    }
    
    cout << "Result (normalized degrees): alpha = " << normalize_angle(phi(0)*180.0/PI) 
         << ", beta = " << normalize_beta(phi(1)*180.0/PI) 
         << ", gamma = " << normalize_angle(phi(2)*180.0/PI) << endl;
}

void levenbergMarquardt(const vector<DataPoint>& data, Vector3d phi, const string& name) {
    cout << "\nLevenberg-Marquardt Method (Set " << name << ")" << endl;
    double lambda = 1e-3;
    int maxIter = 50;
    
    VectorXd e = getResiduals(data, phi(0), phi(1), phi(2));
    double current_norm = e.norm();
    
    for(int iter = 0; iter < maxIter; ++iter) {
        cout << "Iteration " << iter << ": ||e|| = " << current_norm;
        
        MatrixXd J = getJacobian(data, phi(0), phi(1), phi(2));
        Matrix3d JTJ = J.transpose() * J;
        Vector3d JTe = J.transpose() * e;
        
        if (iter == 0) {
            cout << " (Condition number of J^T*J: " << conditionNumber(JTJ) << ")";
        }
        cout << endl;
        
        bool step_accepted = false;
        
        while(!step_accepted) {
            Matrix3d JTJ_lambda = JTJ + lambda * Matrix3d::Identity();
            Vector3d delta = JTJ_lambda.ldlt().solve(-JTe);
            
            Vector3d new_phi = phi + delta;
            VectorXd new_e = getResiduals(data, new_phi(0), new_phi(1), new_phi(2));
            double new_norm = new_e.norm();
            
            if(new_norm < current_norm) {
                phi = new_phi;
                e = new_e;
                current_norm = new_norm;
                lambda /= 3.0;
                step_accepted = true;
            } else {
                lambda *= 5.0;
                if(lambda > 1e10) {
                    cout << "LM stuck (lambda too large)" << endl;
                    step_accepted = true;
                }
            }
        }
        
        if (current_norm < 1e-7) {
            cout << "Converged at iteration " << iter + 1 << endl;
            break;
        }
    }
    
    cout << "Result (normalized degrees): alpha = " << normalize_angle(phi(0)*180.0/PI) 
         << ", beta = " << normalize_beta(phi(1)*180.0/PI) 
         << ", gamma = " << normalize_angle(phi(2)*180.0/PI) << endl;
}

int main() {
    vector<DataPoint> dataA = readData("A.txt");
    vector<DataPoint> dataB = readData("B.txt");
    
    if(dataA.empty() || dataB.empty()) {
        cerr << "Error: check files A.txt and B.txt" << endl;
        return 1;
    }

    Vector3d phi0_A(0.0, 0.0, 0.0);
    Vector3d phi0_B(0.0, 90.0 * PI / 180.0, 0.0);

    cout << "SET A" << endl;
    gaussNewton(dataA, phi0_A, "A");
    levenbergMarquardt(dataA, phi0_A, "A");

    cout << "\nSET B" << endl;
    gaussNewton(dataB, phi0_B, "B");
    levenbergMarquardt(dataB, phi0_B, "B");

    return 0;
}
