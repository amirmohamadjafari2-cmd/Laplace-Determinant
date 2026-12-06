import java.util.Random;

public class LaplaceDeterminant {

    private static final int WARMUP_RUNS = 5;
    private static final int MEASURED_RUNS = 20;
    private static final double EPSILON = 1e-9;

    public static void main(String[] args) {
        runSampleCheck();
        System.out.println();
        runAdditionalTests();
        System.out.println();
        int[] randomSizes = {2, 4, 6, 8, 9};
        runBenchmarkSuite("Random Dense Matrices", randomSizes, true, 42L);
        System.out.println();
        int[] triangularSizes = {2, 5, 10, 15, 20};
        runBenchmarkSuite("Upper-Triangular Matrices", triangularSizes, false, 42L);
    }

    private static void runSampleCheck() {
        double[][] sampleMatrix = {
                {2, -3, 1, 0},
                {2, 0, -1, 4},
                {1, 4, 5, 0},
                {0, 1, 0, 2}
        };
        DeterminantResult result = determinant(sampleMatrix);
        System.out.println("--- Sample Verification ---");
        System.out.printf("Calculated Determinant: %.4f%n", result.value);
        System.out.println("Recursive Calls: " + result.recursiveCalls);
        System.out.println("Expected Determinant: 62");
        printTestResult("Sample Matrix", result.value, 62.0);
    }

    private static void runAdditionalTests() {
        System.out.println("--- Additional Correctness Tests ---");
        double[][] matrix1 = {{7}};
        runSingleTest("1x1 Matrix", matrix1, 7.0);
        double[][] matrix2 = {{1, 2}, {3, 4}};
        runSingleTest("2x2 Matrix", matrix2, -2.0);
        double[][] matrix3 = {{1, 0, 0}, {0, 2, 0}, {0, 0, 3}};
        runSingleTest("Sparse Matrix", matrix3, 6.0);
        double[][] matrix4 = {{1, 2}, {2, 4}};
        runSingleTest("Singular Matrix", matrix4, 0.0);
    }

    private static void runSingleTest(String testName, double[][] matrix, double expectedValue) {
        DeterminantResult result = determinant(matrix);
        System.out.printf("%n%s%n", testName);
        System.out.printf("Calculated: %.4f | Expected: %.4f%n", result.value, expectedValue);
        System.out.println("Recursive Calls: " + result.recursiveCalls);
        printTestResult(testName, result.value, expectedValue);
    }

    private static void printTestResult(String testName, double calculated, double expected) {
        if (Math.abs(calculated - expected) < EPSILON) {
            System.out.println(testName + ": PASSED");
        } else {
            System.out.println(testName + ": FAILED");
        }
    }

    public static void runBenchmarkSuite(String title, int[] sizes, boolean isRandom, long seed) {
        Random random = new Random(seed);
        System.out.println("--- Benchmark: " + title + " ---");
        System.out.printf("%-5s | %-16s | %-14s | %-18s%n", "Size", "Determinant", "Time (ms)", "Recursive Calls");
        for (int n : sizes) {
            double[][] matrix = isRandom
                    ? generateRandomMatrix(n, -5.0, 5.0, random)
                    : generateUpperTriangularMatrix(n, 1.0, 3.0, random);
            for (int i = 0; i < WARMUP_RUNS; i++) {
                determinant(matrix);
            }
            long totalTimeNs = 0;
            long recursiveCalls = 0;
            double det = 0.0;
            for (int i = 0; i < MEASURED_RUNS; i++) {
                long startTime = System.nanoTime();
                DeterminantResult result = determinant(matrix);
                long elapsedTime = System.nanoTime() - startTime;
                totalTimeNs += elapsedTime;
                det = result.value;
                recursiveCalls = result.recursiveCalls;
            }
            double averageTimeMs = (totalTimeNs / (double) MEASURED_RUNS) / 1_000_000.0;
            System.out.printf("%-5d | %-16.4f | %-14.4f | %-18d%n", n, det, averageTimeMs, recursiveCalls);
        }
    }

    public static double[][] generateRandomMatrix(int n, double minValue, double maxValue, Random random) {
        validateGenerationParameters(n, minValue, maxValue, random);
        double[][] matrix = new double[n][n];
        double range = maxValue - minValue;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                matrix[i][j] = minValue + random.nextDouble() * range;
            }
        }
        return matrix;
    }

    public static double[][] generateUpperTriangularMatrix(int n, double minValue, double maxValue, Random random) {
        validateGenerationParameters(n, minValue, maxValue, random);
        double[][] matrix = new double[n][n];
        double range = maxValue - minValue;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                if (i > j) {
                    matrix[i][j] = 0.0;
                } else {
                    matrix[i][j] = minValue + random.nextDouble() * range;
                }
            }
        }
        return matrix;
    }

    private static void validateGenerationParameters(int n, double minValue, double maxValue, Random random) {
        if (n <= 0) {
            throw new IllegalArgumentException("Matrix size must be positive.");
        }
        if (!Double.isFinite(minValue) || !Double.isFinite(maxValue) || minValue > maxValue) {
            throw new IllegalArgumentException("Invalid matrix generation range.");
        }
        if (random == null) {
            throw new IllegalArgumentException("Random instance must not be null.");
        }
    }

    public static class DeterminantResult {
        public final double value;
        public final long recursiveCalls;

        public DeterminantResult(double value, long recursiveCalls) {
            this.value = value;
            this.recursiveCalls = recursiveCalls;
        }
    }

    public static DeterminantResult determinant(double[][] matrix) {
        validateSquareMatrix(matrix);
        long[] recursiveCalls = {0};
        double result = laplaceRecursive(matrix, recursiveCalls);
        return new DeterminantResult(result, recursiveCalls[0]);
    }

    private static void validateSquareMatrix(double[][] matrix) {
        if (matrix == null || matrix.length == 0) {
            throw new IllegalArgumentException("Matrix must not be null or empty.");
        }
        int n = matrix.length;
        for (int i = 0; i < n; i++) {
            if (matrix[i] == null || matrix[i].length != n) {
                throw new IllegalArgumentException("Matrix must be square.");
            }
            for (int j = 0; j < n; j++) {
                if (!Double.isFinite(matrix[i][j])) {
                    throw new IllegalArgumentException("Matrix entries must be finite.");
                }
            }
        }
    }

    /*
     * Time Complexity:
     * Worst Case: O(n!)
     * Selecting the best expansion axis takes O(n^2) time.
     * Constructing each minor matrix takes O(n^2) time.
     *
     * Space Complexity:
     * O(n^3) peak auxiliary space for temporary minor matrices.
     * Recursion Stack: O(n)
     *
     * Optimization:
     * Selects the row or column with the maximum number of zero entries.
     */
    private static double laplaceRecursive(double[][] matrix, long[] recursiveCalls) {
        int n = matrix.length;
        recursiveCalls[0]++;
        if (n == 1) {
            return matrix[0][0];
        }
        if (n == 2) {
            return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0];
        }
        ExpansionAxis axis = selectBestExpansionAxis(matrix);
        double determinant = 0.0;
        if (axis.byRow) {
            int fixedRow = axis.index;
            for (int col = 0; col < n; col++) {
                double entry = matrix[fixedRow][col];
                if (entry == 0.0) {
                    continue;
                }
                double sign = ((fixedRow + col) % 2 == 0) ? 1.0 : -1.0;
                double[][] minor = buildMinorMatrix(matrix, fixedRow, col);
                determinant += sign * entry * laplaceRecursive(minor, recursiveCalls);
            }
        } else {
            int fixedCol = axis.index;
            for (int row = 0; row < n; row++) {
                double entry = matrix[row][fixedCol];
                if (entry == 0.0) {
                    continue;
                }
                double sign = ((row + fixedCol) % 2 == 0) ? 1.0 : -1.0;
                double[][] minor = buildMinorMatrix(matrix, row, fixedCol);
                determinant += sign * entry * laplaceRecursive(minor, recursiveCalls);
            }
        }
        return determinant;
    }

    private static ExpansionAxis selectBestExpansionAxis(double[][] matrix) {
        int n = matrix.length;
        int maxZeros = -1;
        boolean expandByRow = true;
        int bestIndex = 0;
        for (int row = 0; row < n; row++) {
            int zeroCount = 0;
            for (int col = 0; col < n; col++) {
                if (matrix[row][col] == 0.0) {
                    zeroCount++;
                }
            }
            if (zeroCount > maxZeros) {
                maxZeros = zeroCount;
                expandByRow = true;
                bestIndex = row;
            }
        }
        for (int col = 0; col < n; col++) {
            int zeroCount = 0;
            for (int row = 0; row < n; row++) {
                if (matrix[row][col] == 0.0) {
                    zeroCount++;
                }
            }
            if (zeroCount > maxZeros) {
                maxZeros = zeroCount;
                expandByRow = false;
                bestIndex = col;
            }
        }
        return new ExpansionAxis(expandByRow, bestIndex);
    }

    private static double[][] buildMinorMatrix(double[][] matrix, int excludedRow, int excludedCol) {
        int n = matrix.length;
        double[][] minor = new double[n - 1][n - 1];
        int targetRow = 0;
        for (int row = 0; row < n; row++) {
            if (row == excludedRow) {
                continue;
            }
            int targetCol = 0;
            for (int col = 0; col < n; col++) {
                if (col == excludedCol) {
                    continue;
                }
                minor[targetRow][targetCol] = matrix[row][col];
                targetCol++;
            }
            targetRow++;
        }
        return minor;
    }

    private static class ExpansionAxis {
        private final boolean byRow;
        private final int index;

        private ExpansionAxis(boolean byRow, int index) {
            this.byRow = byRow;
            this.index = index;
        }
    }
}
