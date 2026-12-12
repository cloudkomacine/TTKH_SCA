#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>

#define endline '\n'
using namespace std;


///////////////////////////////
const int N = 10;
const int M = N;
const int K = 2;
// (ma trận nxm -> ma trận nxk)


///////////////////////////////
const double EPS = 1e-12; // epsilon
const int MAX_SWEEPS = 1000;
// thông số để giải one sided Jacobi



///////////////////////////////
using Matrix = vector<vector<double>>;
// define matrix



void printMatrix(const Matrix& Z, const string& name) {
    cout << "Ma trận " << name << endline;
    for (vector <double> row : Z) {
        for (double x : row) {
            cout << x << " ";
        }
        cout << endline;
    }
}



///////////////////////////////
Matrix multiply(const Matrix& A, const Matrix& B) {
    int rows = A.size();
    int mid = B.size();
    int cols = B[0].size();

    Matrix matrixAns(rows, vector<double>(cols, 0.0));

    for (int i = 0; i <= rows - 1; i++) {
        for (int j = 0; j <= cols - 1; j++) {
            for (int t = 0; t <= mid - 1; t++) {
                matrixAns[i][j] += A[i][t] * B[t][j];
            }
        }
    }

    return matrixAns;
}
// O(N^2 * K)
// nhân 2 ma trận



//////////////////////////////
#include <random>
#include <chrono>
mt19937_64 rd(chrono::steady_clock::now().time_since_epoch().count());
#define rand rd

int generateRandomInt(int l, int r) {
    return l + rd() % (r - l + 1);
} // tạo hàm gen số nguyên

Matrix generateMatrix() {
    Matrix matrixAns(N, vector<double> (M));
    for (int i = 0; i <= N - 1; i++) {
        for (int j = 0; j<= M - 1; j++) {
            matrixAns[i][j] = (double) generateRandomInt(0, 100) / 10;
        }
    }
    return matrixAns;
}
// O(N^2)

Matrix scaleData(const Matrix& Q, vector<double>& mean, vector<double>& stdDev) {
    // Q là ma trận dữ liệu gốc, mean[j] là trung bình cột j,
    // stdDev[j] là độ lệch chuẩn cột j
    mean.assign(M, 0.0);
    stdDev.assign(M, 0.0);

    for (int j = 0; j <= M - 1; j++) {
        for (int i = 0; i <= N - 1; i++) {
            mean[j] += Q[i][j];
        }

        mean[j] /= N;
    }
    // tính vector mean
    for (int j = 0; j <= M - 1; j++) {
        double sum = 0.0;
        for (int i = 0; i <= N - 1; i++) {
            double d = Q[i][j] - mean[j];
            sum += d * d;
        }

        stdDev[j] = sqrt(sum / (N - 1));
    }
    // tính vector độ lệch chuẩn


    Matrix P(N, vector<double>(M, 0.0));
    for (int i = 0; i <= N - 1; i++) {
        for (int j = 0; j <= M - 1; j++) {
            if (stdDev[j] > EPS) {
                P[i][j] = (Q[i][j] - mean[j]) / stdDev[j];
            } else {
                P[i][j] = 0.0;
            }
            // if else cái này để không bị 1 / 0 (đã bug)
        }
    }
    return P;
}
// O(N^2)

double columnDotProduct(const Matrix& B, int p, int q) {
    double sum = 0.0;

    for (int i = 0; i <= N - 1; i++) {
        sum += B[i][p] * B[i][q];
    }

    return sum;
}
// O(N)
// tính tích vô hướng 2 cột p và q của ma trận

/*
giải thích về thuật one sided jacobi:
- ta muốn svd 1 ma trận P nào đó thành dạng P = U * Sigma * V_T
- ban đầu khởi tạo 1 ma trận B = P, 1 ma trận V = I => B = P * V
- lúc này ta sẽ cố gắng biến B thành ma trận trực giao bằng cách
thực hiện nhiều lần việc nhân 2 cột p, q được xác định là chưa 
trực giao của chúng với 1 ma trận kích thước 2x2(nói cách khác
là cố co giá trị tích vô hướng của chúng về xấp xỉ 0 (do sai số
của số thực nên sẽ đưa về < epsilon)
- khi các cột p, q của B được nhân với ma trận 2x2 kể trên,
ta cũng nhân ma trận V với ma trận 2x2 này để duy trì đẳng thức
B = P * V
- đến đây, ta đã tìm được ma trận V trong svd. tiếp theo, ta có thể
tiếp tục tìm U và sigma bằng việc tính toán với vector B khá đơn giản
với uj = bj / sigma_j, với sigma_j = độ dài cột bj (c/m:
uj = bj /sigma_j => lấy độ dài => ||uj|| = ||bj|| / sigma_j
mà ||uj|| = 1 => dpc/m)
- nếu mn để ý thì chẳng hạn đưa 2 vector a, b trực chuẩn với nhau
rồi lại trực chuẩn hóa b và c sẽ khiến cho a và b có thể không 
trực chuẩn nữa??? nhưng thuật được chứng minh là sau mỗi lần
trực chuẩn hóa 2 cột thì đều khiến tổng bình phương các tích vô
hướng(mình cần giảm các tích vô hướng về 0 -> cái tổng này cũng
phải về 0) đều giảm xuống 1 lượng. bởi vậy:
- khi số lần sweep -> oo sẽ đưa B và 
V về dạng ma trận trực giao. Tuy nhiên để tránh while (true) (chẳng
hạn bởi số lần sweep cần đạt được để đưa tích vô hướng về sát 0 là
quá lớn, hoặc do sai số số thực,...) nên sinh ra cái const SWEEP bên
trên để giới hạn số lần quét
*/

double calculateTau(double alpha, double beta, double gamma) {
    double zeta = (beta - alpha) / (2 * gamma);
    
    double tau = 0;
    if (zeta < 0) {
        tau = -1;
    }
    else {
        tau = 1;
    }


    tau *= 1 / (abs(zeta) + sqrt(1 + zeta * zeta));
    // tau = sign() / (abs(zeta) + sqrt(1 + zeta * zeta));
    return tau;
}

void jacobiSVD(const Matrix& P, Matrix& U, vector<double>& S,Matrix& V) {
    Matrix B = P;

    V.assign(M, vector<double>(M, 0.0));
    for (int i = 0; i <= M - 1; i++) {
        V[i][i] = 1.0;
    }


    for (int sweep = 1; sweep <= MAX_SWEEPS; sweep++) {
        bool changed = false;

        for (int p = 0; p <= M - 1; p++) {
            for (int q = p + 1; q <= M - 1; q++) {
                double alpha = columnDotProduct(B, p, p);
                double beta  = columnDotProduct(B, q, q);
                double gamma = columnDotProduct(B, p, q);
                double tau = calculateTau(alpha, beta, gamma);
                // như vậy, cos của góc giữa 2 cột là gamma / sqrt(alpha * beta)
                // (dựa trên định nghĩa tích vô hướng)

                if (abs(gamma) / sqrt(alpha * beta) <= EPS) {
                    continue;
                }

                changed = true;
                double c = 1 / sqrt( 1 + tau * tau);
                double s = c * tau;


                for (int i = 0; i <= N - 1; i++) {
                    double bp = B[i][p];
                    double bq = B[i][q];

                    B[i][p] = c * bp - s * bq;
                    B[i][q] = s * bp + c * bq;
                }
                // co 2 cột p và q của B lại

                for (int i = 0; i <= M - 1; i++) {
                    double vp = V[i][p];
                    double vq = V[i][q];

                    V[i][p] = c * vp - s * vq;
                    V[i][q] = s * vp + c * vq;
                }
                // làm điều tương tự với V
            }
        }

        if (!changed) {
            break;
        }
        // cố gắng dừng sớm (hoặc phí độ phức tạp để kiểm tra)
    }
    // lúc này, B = P * V với B và V là 2 ma trận trực giao.
    // dễ dàng biến đổi B = U * sigma
    // U: uj = bj / sigma_j (1 <= j <= M)
    // sigma (ký hiệu tổng sigma): ma trận đường chéo với các
    // giá trị trên đường chéo là các sigma từ lớn -> nhỏ


    // bây giờ sort lại V theo các giá trị sigma
    S.assign(M, 0.0);
    for (int j = 0; j <= M - 1; j++) {
        for (int i = 0; i <= N - 1; i++) {
            S[j] += B[i][j] * B[i][j];
        }

        S[j] = sqrt(S[j]);
    }

    vector<int> index(M);
    for (int i = 0; i <= M - 1; i++) {
        index[i] = i;
    }

    sort(index.begin(), index.end(),[&](int a, int b) {
            return S[a] > S[b];
        }
    );
    // index là các giá trị thứ i. ta sort mảng index lại dựa theo
    // độ lớn của sigma_i từ lớn -> nhỏ


    vector<double> sortedS(M);
    Matrix sortedV(M, vector<double>(M));
    Matrix sortedB(N, vector<double>(M));

    for (int j = 0; j <= M - 1; j++) {
        int old = index[j];

        sortedS[j] = S[old];
        for (int i = 0; i <= M - 1; i++) {
            sortedV[i][j] = V[i][old];
        }
        for (int i = 0; i <= N - 1; i++) {
            sortedB[i][j] = B[i][old];
        }
    }
    S = sortedS;
    V = sortedV;
    B = sortedB;
    // tmp các mảng sigma, B và V về vị trí theo logic sort


    U.assign(N, vector<double>(M, 0.0));
    for (int j = 0; j <= M - 1; j++) {
        if (S[j] > EPS) {
            for (int i = 0; i <= N - 1; i++) {
                U[i][j] = B[i][j] / S[j];
            }
        }
    }
    // tính U cho vui
}
// O(MAX_SWEEPS * N^3). MAX_SWEEPS = const => O(N^3) 

Matrix selectComponents(const Matrix& V) {
    Matrix V_K(M, vector<double>(K));

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            V_K[i][j] = V[i][j];
        }
    }

    return V_K;
}
// O(N * K)
// tạo ra ma trận V_K chứa k cột đầu tiên của V
// (k vector kỳ dị phải ứng với phương sai lớn nhất)


Matrix reduceDimension(const Matrix& P, const Matrix& V_K) {
    return multiply(P, V_K);
}
// trả về ma trận kết quả Z = P * V_K

void retainedData(const vector<double>& S) {
    double total = 0.0;

    for (double sigma : S) {
        total += sigma * sigma;
    }


    double retained = 0.0;
    for (int i = 0; i <= K - 1; i++) {
        double ratio = (S[i] * S[i]) / total;
        retained += ratio;
    }

    cout << retained * 100 << "%" << endline;
}
// O(N)

void initiate() {

}

void solve() {
    Matrix Q = generateMatrix(); // sinh ma trận dữ liệu gốc Q


    vector<double> mean, stdDev;
    Matrix P = scaleData(Q, mean, stdDev); // chuẩn hóa Q thành P
    // đồng thời tính giá trị trung bình cột, độ lệch chuẩn cột


    Matrix U, V;
    vector<double> S;
    // khởi tạo U, S, V để tính one-sided jacobi tìm svd từ B = P * V
    // khởi tạo vector<double> S cho tiết kiệm vì không cần dùng dạng
    // ma trận của S
    jacobiSVD(P, U, S, V);


    Matrix V_K = selectComponents(V);
    // chọn ra k vector đầu tiên của V

    Matrix Z = reduceDimension(P, V_K);
    // chiếu ma trận P lên k vector cột đầu tiên của V
    // => kết quả là ma trận giảm chiều Z = P * V_K



    printMatrix(Z, "kết quả");
    retainedData(S);
}


void fastInOut() {
    ios_base::sync_with_stdio(0);
    cin.tie(0); 
    cout.tie(0);
}

void takeInput() {
    freopen("test.inp", "r", stdin);
    freopen("test.out", "w", stdout);

}

int main() {
    fastInOut();
    takeInput();

    initiate();
    solve();

    cerr << "Running time: " << 1000.0 * clock() / CLOCKS_PER_SEC << " millisecond(s)\n";
}

// marionette
